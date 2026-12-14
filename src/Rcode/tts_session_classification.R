# Classify one session from its saved primary criterion evidence.

# Return the versioned fitted rule. Input: none. Returns a named list with
# dimensionless identity, slope limit (choices/reward), and intercept/IQR limits
# (choices). The absolute slope limit is strict; both choice limits inclusive.
tts_primary_session_rule <- function() {
  list(id = "fitted_primary", version = "1", abs_slope_lt = 0.5, intercept_le = 4, residual_iqr_le = 3)
}

# Evaluate the primary rule using the saved numerical estimates in a session RDS.
# Args: result list(blocks, features, predictions, meta) from the criterion
# runner, and support one-row data.frame with mouse/session and original,
# eligible, excluded and invalid-TTS block counts and original final block index.
# Returns one keyed row. B is signed choices/reward, A and residual spread are
# choices. Rule flags are logical and absent when the estimate is unavailable.
classify_tts_session <- function(result, support) {
  audit_fields <- c("mouse", "session", "n_eligible", "n_original", "n_excluded", "n_invalid_tts", "last_block_ix")
  classification_columns(support, audit_fields, "session support")
  if (nrow(support) != 1L) stop("Session support must have exactly one roster key.", call. = FALSE)
  classification_ids(support$mouse, "support mouse")
  classification_ids(support$session, "support session")
  if (!is.list(result) || !is.list(result$meta) || !is.list(result$meta$cache_key) ||
      !identical(result$meta$cache_key$mouse, support$mouse) ||
      !identical(result$meta$cache_key$session, support$session)) {
    stop("Criterion result ownership differs from the support mouse/session key.", call. = FALSE)
  }
  blocks <- result$blocks
  key_fields <- c("row_id", "mouse", "session", "block_ix")
  classification_columns(blocks, c(key_fields, "tts", "nrew", "side", "fold_id"), "eligible blocks")
  classification_ids(blocks$row_id, "block row_id")
  if (anyDuplicated(blocks$row_id) || anyDuplicated(blocks$block_ix) ||
      !is.numeric(blocks$block_ix) || any(!is.finite(blocks$block_ix) | blocks$block_ix < 0 |
                                        blocks$block_ix != floor(blocks$block_ix)) ||
      !all(blocks$mouse %in% support$mouse) || !all(blocks$session %in% support$session)) {
    stop("Criterion blocks have duplicate, malformed or foreign original block keys.", call. = FALSE)
  }
  if (!is.numeric(blocks$tts) || any(!is.finite(blocks$tts) | blocks$tts < 0) ||
      !is.numeric(blocks$nrew) || any(!is.finite(blocks$nrew) | blocks$nrew < 0) ||
      !all(blocks$side %in% c("right", "left"))) {
    stop("Eligible blocks require finite nonnegative TTS/rewards and a right/left side.", call. = FALSE)
  }
  counts <- unlist(support[c("n_eligible", "n_original", "n_excluded", "n_invalid_tts")], use.names = FALSE)
  if (!is.numeric(counts) || any(!is.finite(counts) | counts < 0 | counts != floor(counts)) ||
      support$n_eligible != nrow(blocks) || support$n_eligible + support$n_excluded != support$n_original ||
      support$n_invalid_tts > support$n_excluded ||
      (nrow(blocks) > 0L && (!is.finite(support$last_block_ix) || support$last_block_ix < max(blocks$block_ix)))) {
    stop("Eligible block counts or last recorded block disagree with the session support.", call. = FALSE)
  }

  feature <- select_tts_primary_feature(result$features, support)
  validate_tts_primary_predictions(result$predictions, blocks, feature$status == "ok")
  rule <- tts_primary_session_rule()
  estimates <- c(B = feature$average_reward_slope, A = feature$average_intercept, residual_iqr = feature$residual_iqr)
  estimates[!is.finite(estimates)] <- NA_real_
  passes <- c(slope_pass = abs(estimates[["B"]]) < rule$abs_slope_lt,
              intercept_pass = estimates[["A"]] <= rule$intercept_le,
              iqr_pass = estimates[["residual_iqr"]] <= rule$residual_iqr_le)
  if (feature$status != "ok" || anyNA(passes)) {
    label <- "unavailable"
    reason <- if (!is.na(feature$reason) && nzchar(feature$reason)) feature$reason else if (feature$status != "ok") {
      paste("Saved fit status", feature$status)
    } else paste("Missing estimate", paste(names(estimates)[is.na(estimates)], collapse = ", "))
  } else {
    label <- if (all(passes)) "criterion-met" else "criterion-unmet"
    reason <- ""
  }
  side_fields <- c("n_blocks", "n_distinct_nrew", "min_nrew", "max_nrew", "n_zero", "intercept_extrapolated")
  side_support <- feature[intersect(c(paste0("right_", side_fields), paste0("left_", side_fields)), names(feature))]
  output <- cbind(support, rule_id = rule$id, rule_version = rule$version, as.list(estimates), as.list(passes),
                  label = label, reason = reason, fit_status = feature$status, warnings = feature$warnings,
                  residual_sd = feature$residual_sd, residual_mad_raw = feature$residual_mad_raw, side_support)
  rownames(output) <- NULL
  output
}

# Select the additive elastic-net lambda.min feature and check its provenance.
# Args: features data.frame from criterion result, support one-row audit table.
# Returns one feature row. B is choices/reward; A and residual spread are choices.
select_tts_primary_feature <- function(features, support) {
  estimate_fields <- c("average_reward_slope", "average_intercept", "residual_iqr", "residual_sd", "residual_mad_raw")
  classification_columns(features, c("mouse", "session", "model_formula", "model_type", "alpha", "lambda_choice",
                                     "n_valid_blocks", "status", "reason", "warnings", estimate_fields),
                         "criterion features")
  selected <- features$model_formula %in% "rewards_plus_side" & features$model_type %in% "elastic_net" &
    features$alpha %in% 0.5 & features$lambda_choice %in% "lambda.min"
  feature <- features[selected, , drop = FALSE]
  if (nrow(feature) != 1L) stop("Expected one primary criterion feature key.", call. = FALSE)
  if (!identical(feature$mouse, support$mouse) || !identical(feature$session, support$session) ||
      !isTRUE(feature$n_valid_blocks == support$n_eligible)) {
    stop("Primary feature owner or eligible count differs from session support.", call. = FALSE)
  }
  classification_ids(feature$status, "primary fit status")
  if (!all(vapply(feature[estimate_fields], is.numeric, logical(1)))) {
    stop("Primary saved estimates must have numeric types.", call. = FALSE)
  }
  feature
}

# Reconcile successful selected predictions to every original eligible block.
# Args: predictions and blocks data.frames from criterion RDS, successful
# logical scalar. Returns NULL or a key/coverage error. TTS values use choices.
validate_tts_primary_predictions <- function(predictions, blocks, successful) {
  keys <- c("row_id", "mouse", "session", "block_ix")
  classification_columns(predictions, c(keys, "tts", "nrew", "side", "fold_id", "model_formula", "lambda_choice",
                                        "predicted_tts", "residual"),
                         "criterion predictions")
  primary <- predictions[predictions$model_formula %in% "rewards_plus_side" &
                           predictions$lambda_choice %in% "lambda.min", , drop = FALSE]
  expected <- if (successful) nrow(blocks) else 0L
  if (nrow(primary) != expected || anyDuplicated(primary$row_id)) {
    stop("Primary prediction coverage does not match the eligible block keys and fit status.", call. = FALSE)
  }
  if (successful) {
    original <- match(primary$row_id, blocks$row_id)
    if (anyNA(original) || !identical(primary$mouse, blocks$mouse[original]) ||
        !identical(primary$session, blocks$session[original]) ||
        !isTRUE(all(primary$block_ix == blocks$block_ix[original] & primary$tts == blocks$tts[original] &
                     primary$nrew == blocks$nrew[original] & primary$fold_id == blocks$fold_id[original])) ||
        !identical(as.character(primary$side), as.character(blocks$side[original])) ||
        !is.numeric(primary$predicted_tts) || !is.numeric(primary$residual) ||
        any(!is.finite(primary$predicted_tts) | !is.finite(primary$residual))) {
      stop("Primary prediction keys or outcomes do not match the saved eligible blocks.", call. = FALSE)
    }
  }
  invisible(NULL)
}

# Rank the complete roster per mouse by the recorded wall-clock timestamp.
# Args: roster data.frame(n,p) with unique character mouse/session identities
# using the mouse_YYYY-MM-DD_HHMMSS convention. Returns rows in input order,
# with session_date (Date) and session_order (integer, one-based within mouse).
rank_tts_classification_roster <- function(roster) {
  classification_columns(roster, c("mouse", "session"), "criterion roster")
  classification_ids(roster$mouse, "roster mouse")
  classification_ids(roster$session, "roster session")
  if (!nrow(roster) || anyDuplicated(roster$session)) {
    stop("Criterion roster must contain unique full session IDs.", call. = FALSE)
  }
  timestamp <- substring(roster$session, nchar(roster$mouse) + 2L)
  stamp_format <- "%Y-%m-%d_%H%M%S"
  # UTC here is a neutral representation of the recorded wall-clock fields.
  parsed <- as.POSIXct(timestamp, format = stamp_format, tz = "UTC")
  if (anyNA(parsed) || !all(roster$session == paste0(roster$mouse, "_", timestamp)) ||
      !all(timestamp == format(parsed, stamp_format, tz = "UTC")) || anyDuplicated(data.frame(roster$mouse, parsed))) {
    stop("Roster has invalid or ambiguous recorded session timestamps.", call. = FALSE)
  }
  roster$session_date <- as.Date(parsed, tz = "UTC")
  roster$session_order <- integer(nrow(roster))
  for (rows in split(seq_len(nrow(roster)), roster$mouse)) {
    roster$session_order[rows[order(parsed[rows])]] <- seq_along(rows)
  }
  roster
}

# Check required columns. Args: table data.frame(n,p), columns and label
# character vectors. Returns NULL or a schema error. No physical units.
classification_columns <- function(table, columns, label) {
  if (!is.data.frame(table) || !all(columns %in% names(table))) {
    stop(label, " must contain columns ", paste(columns, collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Check character identities. Args: values character(n), label character(1).
# Returns NULL or a nonempty-key validation error. No physical units.
classification_ids <- function(values, label) {
  if (!is.character(values) || anyNA(values) || any(!nzchar(trimws(values)))) {
    stop(label, " must contain nonmissing character keys.", call. = FALSE)
  }
  invisible(NULL)
}
