# Classify one session from its saved primary criterion evidence.

# Return the versioned fitted rule. Input: none. Returns a named list with
# dimensionless identity, slope limit (choices/reward), and intercept/IQR limits
# (choices). The absolute slope limit is strict; both choice limits inclusive.
tts_primary_session_rule <- function() {
  list(id = "fitted_primary", version = "1", abs_slope_lt = 0.5, intercept_le = 4, residual_iqr_le = 3)
}

# Inputs: numeric scalars B (choices/reward), A and residual_iqr (choices),
# and character fit_status and reason. Returns one row with the versioned rule,
# estimates, logical component flags, label and unavailability reason.
evaluate_tts_primary_rule <- function(B, A, residual_iqr, fit_status, reason) {
  rule <- tts_primary_session_rule()
  estimates <- c(B = B, A = A, residual_iqr = residual_iqr)
  estimates[!is.finite(estimates)] <- NA_real_
  passes <- c(slope_pass = abs(estimates[["B"]]) < rule$abs_slope_lt,
              intercept_pass = estimates[["A"]] <= rule$intercept_le,
              iqr_pass = estimates[["residual_iqr"]] <= rule$residual_iqr_le)
  if (fit_status != "ok" || anyNA(passes)) {
    label <- "unavailable"
    reason <- if (!is.na(reason) && nzchar(reason)) reason else if (fit_status != "ok") {
      paste("Saved fit status", fit_status)
    } else paste("Missing estimate", paste(names(estimates)[is.na(estimates)], collapse = ", "))
  } else {
    label <- if (all(passes)) "criterion-met" else "criterion-unmet"
    reason <- ""
  }
  data.frame(rule_id = rule$id, rule_version = rule$version, as.list(estimates), as.list(passes),
             label = label, reason = reason)
}

# Return the seven versioned rules. Input: none. Returns data.frame(7,p) with
# slope limits in choices/reward, location limits in choices, and spread limits
# in choices for IQR or percent of eligible blocks for pct_tts_gt5.
tts_expanded_session_rules <- function() {
  primary <- tts_primary_session_rule()
  data.frame(
    rule_id = c(primary$id, "fitted_iqr_325", "slow_15", "slow_18", "fitted_modified", "observed_iqr_3", "observed_iqr_325"),
    rule_version = primary$version,
    abs_slope_limit = c(rep(primary$abs_slope_lt, 4L), 0.4, rep(primary$abs_slope_lt, 2L)),
    slope_inclusive = c(FALSE, FALSE, FALSE, FALSE, TRUE, FALSE, FALSE),
    location_field = c(rep("A", 5L), "median_tts", "median_tts"),
    location_limit = primary$intercept_le,
    spread_field = c("residual_iqr", "residual_iqr", "pct_tts_gt5", "pct_tts_gt5",
                     "residual_iqr", "observed_iqr", "observed_iqr"),
    spread_limit = c(primary$residual_iqr_le, 3.25, 15, 18, 3.25, 3, 3.25)
  )
}

# Compute observed evidence and classify it alongside the saved fitted estimates.
# Args: criterion result and one support row as in classify_tts_session().
# Returns list(session, labels), one evidence row and seven rule rows in defined
# order. Observed statistics and fitted spread are in choices, B in choices per
# rewarded trial, pct_tts_gt5 in percent. Label flags describe each rule's own
# components; intercept_pass and iqr_pass alias location_pass and spread_pass.
classify_tts_session_expanded <- function(result, support) {
  primary <- classify_tts_session(result, support)
  session <- cbind(primary, observed_session_tts(result$blocks$tts))
  rules <- tts_expanded_session_rules()
  labels <- session[rep(1L, nrow(rules)), , drop = FALSE]
  rownames(labels) <- NULL
  labels$rule_id <- rules$rule_id
  labels$rule_version <- rules$rule_version
  labels$failure_combination <- rep(NA_character_, nrow(rules))
  labels$location_pass <- labels$spread_pass <- rep(NA, nrow(rules))

  for (index in seq_len(nrow(rules))) {
    rule <- rules[index, , drop = FALSE]
    slope <- if (rule$slope_inclusive) abs(session$B) <= rule$abs_slope_limit else abs(session$B) < rule$abs_slope_limit
    location <- session[[rule$location_field]] <= rule$location_limit
    spread <- session[[rule$spread_field]] <= rule$spread_limit
    if (rule$spread_field == "pct_tts_gt5") {
      spread <- if (session$n_eligible > 0L) 100 * session$n_tts_gt5 <= rule$spread_limit * session$n_eligible else NA
    }
    flags <- c(slope = slope, intercept = location, spread = spread)
    labels$slope_pass[index] <- slope
    labels$location_pass[index] <- labels$intercept_pass[index] <- location
    labels$spread_pass[index] <- labels$iqr_pass[index] <- spread
    if (session$fit_status != "ok") {
      labels$label[index] <- "unavailable"
      labels$reason[index] <- primary$reason
    } else if (anyNA(flags)) {
      labels$label[index] <- "unavailable"
      required <- c("B", rule$location_field, rule$spread_field)
      labels$reason[index] <- paste("Missing estimate", paste(required[is.na(flags)], collapse = ", "))
    } else {
      labels$label[index] <- if (all(flags)) "criterion-met" else "criterion-unmet"
      labels$reason[index] <- ""
      if (!all(flags)) labels$failure_combination[index] <- paste(names(flags)[!flags], collapse = "+")
    }
  }

  # Keep the primary label and availability wording shared with primary-only runs.
  labels$label[1L] <- primary$label
  labels$reason[1L] <- primary$reason
  session$label <- labels$label[1L]
  inspection_ids <- c("fitted_primary", "fitted_iqr_325", "slow_15", "slow_18")
  inspected <- labels$label[match(inspection_ids, labels$rule_id)]
  session$agreement <- if (anyNA(inspected) || any(inspected == "unavailable")) {
    "unavailable"
  } else if (all(inspected == "criterion-met")) {
    "all_met"
  } else if (all(inspected == "criterion-unmet")) {
    "all_unmet"
  } else "mixed"
  list(session = session, labels = labels)
}

# Summarize observed eligible-block TTS once across both sides. Args: numeric
# vector in choices. Returns one row with type-7 summaries and raw MAD in
# choices, integer slow count and percent over the original eligible blocks.
observed_session_tts <- function(tts) {
  if (!length(tts)) {
    return(data.frame(median_tts = NA_real_, p90_tts = NA_real_, observed_iqr = NA_real_, observed_mad_raw = NA_real_,
                      n_tts_gt5 = 0L, pct_tts_gt5 = NA_real_))
  }
  quantiles <- stats::quantile(tts, c(0.25, 0.5, 0.75, 0.9), names = FALSE, type = 7L)
  n_slow <- sum(tts > 5)
  data.frame(median_tts = quantiles[2L], p90_tts = quantiles[4L], observed_iqr = quantiles[3L] - quantiles[1L],
             observed_mad_raw = stats::median(abs(tts - quantiles[2L])), n_tts_gt5 = n_slow,
             pct_tts_gt5 = 100 * n_slow / length(tts))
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
  decision <- evaluate_tts_primary_rule(feature$average_reward_slope, feature$average_intercept,
                                        feature$residual_iqr, feature$status, feature$reason)
  side_fields <- c("n_blocks", "n_distinct_nrew", "min_nrew", "max_nrew", "n_zero", "intercept_extrapolated")
  side_support <- feature[intersect(c(paste0("right_", side_fields), paste0("left_", side_fields)), names(feature))]
  output <- cbind(support, decision, fit_status = feature$status, warnings = feature$warnings,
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
