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
  evidence <- data.frame(B = B, A = A, residual_iqr = residual_iqr, fit_status = fit_status, reason = reason)
  evaluated <- evaluate_tts_rules(evidence, tts_expanded_session_rules()[1L, ])
  evaluated[c("rule_id", "rule_version", "B", "A", "residual_iqr", "slope_pass",
              "intercept_pass", "iqr_pass", "label", "reason")]
}

# Inputs: rule definitions with the schema and physical units documented by
# tts_expanded_session_rules(). Returns canonical columns and unique ID/version
# keys. The supported location and spread fields come from saved evidence.
validate_tts_rules <- function(rules) {
  fields <- names(tts_expanded_session_rules())
  if (!is.data.frame(rules) || !nrow(rules) || anyDuplicated(names(rules)) || !setequal(names(rules), fields)) {
    stop("Rules require exactly these columns: ", paste(fields, collapse = ", "), call. = FALSE)
  }
  keys <- rules[c("rule_id", "rule_version")]
  if (!all(vapply(keys, function(values) {
    is.character(values) && !anyNA(values) && all(grepl("^[A-Za-z0-9_.-]+$", values))
  }, logical(1))) || anyDuplicated(keys)) {
    stop("Rule IDs and versions must form unique nonempty character keys.", call. = FALSE)
  }
  if (!is.logical(rules$slope_inclusive) || anyNA(rules$slope_inclusive)) {
    stop("Rule slope_inclusive must be TRUE or FALSE.", call. = FALSE)
  }
  if (!is.character(rules$location_field) || !all(rules$location_field %in% c("A", "median_tts")) ||
      !is.character(rules$spread_field) || !all(rules$spread_field %in% c("residual_iqr", "observed_iqr", "pct_tts_gt5"))) {
    stop("Unsupported rule location or spread field.", call. = FALSE)
  }
  limits <- rules[c("abs_slope_limit", "location_limit", "spread_limit")]
  if (!all(vapply(limits, function(values) is.numeric(values) && all(is.finite(values)), logical(1))) ||
      any(rules$abs_slope_limit < 0 | rules$spread_limit < 0 |
          (rules$spread_field == "pct_tts_gt5" & rules$spread_limit > 100))) {
    stop("Rule limits must be finite and within the slope, spread and percent domains.", call. = FALSE)
  }
  rules <- rules[fields]
  rules[names(limits)] <- lapply(limits, as.numeric)
  rownames(rules) <- NULL
  rules
}

# Input: optional rule CSV path. Returns the seven built-in definitions and
# any additional versions. CSV columns, limits and units match the registry.
read_tts_rule_registry <- function(path = NULL) {
  defaults <- tts_expanded_session_rules()
  if (is.null(path)) return(defaults)
  supplied <- utils::read.csv(path, colClasses = "character", check.names = FALSE, row.names = NULL)
  if (!setequal(names(supplied), names(defaults)) || anyDuplicated(names(supplied))) {
    stop("Rule CSV columns must match the built-in rule definitions.", call. = FALSE)
  }
  supplied$slope_inclusive <- c("TRUE" = TRUE, "FALSE" = FALSE)[toupper(supplied$slope_inclusive)]
  limits <- c("abs_slope_limit", "location_limit", "spread_limit")
  supplied[limits] <- lapply(supplied[limits], function(values) suppressWarnings(as.numeric(values)))
  supplied <- validate_tts_rules(supplied)
  default_keys <- paste(defaults$rule_id, defaults$rule_version, sep = "@")
  previous <- match(paste(supplied$rule_id, supplied$rule_version, sep = "@"), default_keys)
  for (index in which(!is.na(previous))) {
    if (!identical(as.list(supplied[index, ]), as.list(defaults[previous[index], ]))) {
      stop("Rule definition conflicts with ", default_keys[previous[index]], ".", call. = FALSE)
    }
  }
  validate_tts_rules(rbind(defaults, supplied[is.na(previous), ]))
}

# Inputs: registry and one character ID/version pair. Returns exactly one
# verified rule definition with the same limits and units as the registry.
select_tts_rule <- function(rules, rule_id, rule_version) {
  rules <- validate_tts_rules(rules)
  classification_ids(rule_id, "rule ID")
  classification_ids(rule_version, "rule version")
  if (length(rule_id) != 1L || length(rule_version) != 1L) stop("Select one rule ID and version.", call. = FALSE)
  selected <- rules[rules$rule_id == rule_id & rules$rule_version == rule_version, , drop = FALSE]
  if (nrow(selected) != 1L) stop("Unknown rule ", rule_id, "@", rule_version, ".", call. = FALSE)
  rownames(selected) <- NULL
  selected
}

# Inputs: evidence data.frame with fit_status and reason, optionally owner
# and split keys, B in choices/reward, locations and IQRs in choices, and
# integer eligible/slow counts. Rules use the registry schema. Returns one
# row per evidence row and rule key in evidence order, with component flags.
evaluate_tts_rules <- function(evidence, rules) {
  rules <- validate_tts_rules(rules)
  classification_columns(evidence, c("fit_status", "reason"), "criterion evidence")
  numeric_fields <- c("B", "A", "residual_iqr", "median_tts", "observed_iqr", "pct_tts_gt5",
                      "n_eligible", "n_tts_gt5")
  for (field in numeric_fields) {
    if (!field %in% names(evidence)) evidence[[field]] <- rep(NA_real_, nrow(evidence))
    if (!is.numeric(evidence[[field]])) stop("Criterion evidence ", field, " must be numeric.", call. = FALSE)
    evidence[[field]][!is.finite(evidence[[field]])] <- NA
  }
  count <- evidence$n_eligible
  slow <- evidence$n_tts_gt5
  valid_count <- is.finite(count) & is.finite(slow) & count > 0 & slow >= 0 & slow <= count &
    count == floor(count) & slow == floor(slow)
  failed_fit <- !evidence$fit_status %in% "ok"
  decisions <- lapply(seq_len(nrow(rules)), function(index) {
    rule <- rules[index, ]
    slope <- if (rule$slope_inclusive) abs(evidence$B) <= rule$abs_slope_limit else abs(evidence$B) < rule$abs_slope_limit
    location <- evidence[[rule$location_field]] <= rule$location_limit
    spread <- evidence[[rule$spread_field]] <= rule$spread_limit
    if (rule$spread_field == "pct_tts_gt5") {
      # Compare the unrounded integer fraction, even if the saved percent is missing.
      spread <- rep(NA, nrow(evidence))
      spread[valid_count] <- 100 * slow[valid_count] <= rule$spread_limit * count[valid_count]
    }
    required <- c("B", rule$location_field, rule$spread_field)
    flags <- cbind(slope = slope, intercept = location, spread = spread)
    missing <- rowSums(is.na(flags)) > 0L
    unmet <- !(failed_fit | missing) & rowSums(!flags, na.rm = TRUE) > 0L
    decision <- evidence
    decision$rule_id <- rep(rule$rule_id, nrow(evidence))
    decision$rule_version <- rep(rule$rule_version, nrow(evidence))
    decision$slope_pass <- slope
    decision$location_pass <- decision$intercept_pass <- location
    decision$spread_pass <- decision$iqr_pass <- spread
    decision$label <- rep("criterion-met", nrow(evidence))
    decision$label[unmet] <- "criterion-unmet"
    decision$label[failed_fit | missing] <- "unavailable"
    decision$reason <- rep("", nrow(evidence))
    decision$reason[failed_fit] <- ifelse(
      !is.na(evidence$reason[failed_fit]) & nzchar(evidence$reason[failed_fit]), evidence$reason[failed_fit],
      paste("Saved fit status", evidence$fit_status[failed_fit]))
    decision$reason[missing & !failed_fit] <- vapply(which(missing & !failed_fit), function(row) {
      paste("Missing estimate", paste(required[is.na(flags[row, ])], collapse = ", "))
    }, character(1))
    decision$failure_combination <- rep(NA_character_, nrow(evidence))
    decision$failure_combination[unmet] <- vapply(which(unmet), function(row) {
      paste(colnames(flags)[!flags[row, ]], collapse = "+")
    }, character(1))
    decision
  })
  labels <- do.call(rbind, decisions)
  labels <- labels[order(rep(seq_len(nrow(evidence)), times = nrow(rules)), method = "radix"), , drop = FALSE]
  rownames(labels) <- NULL
  labels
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
# Args: criterion result and one support row as in classify_tts_session(),
# rule registry and one reference row. Returns list(session, labels) with one
# evidence row and the requested labels. Units match evaluate_tts_rules().
classify_tts_session_expanded <- function(result, support, rules = tts_expanded_session_rules(),
                                          reference = tts_expanded_session_rules()[1L, ]) {
  primary <- classify_tts_session(result, support)
  session <- cbind(primary, observed_session_tts(result$blocks$tts))
  classify_tts_session_evidence(session, rules, reference)
}

# Inputs: one whole-session evidence row, registry and one reference row.
# Returns its evidence with the selected reference decision and all rule labels.
classify_tts_session_evidence <- function(session, rules, reference) {
  resolved <- select_tts_rule(rules, reference$rule_id, reference$rule_version)
  if (!identical(resolved, validate_tts_rules(reference))) {
    stop("Reference rule differs from the registry definition.", call. = FALSE)
  }
  labels <- evaluate_tts_rules(session, rules)
  selected <- labels$rule_id == reference$rule_id & labels$rule_version == reference$rule_version
  decision_fields <- c("rule_id", "rule_version", "slope_pass", "intercept_pass", "iqr_pass", "label", "reason")
  session[decision_fields] <- labels[selected, decision_fields]
  inspection_ids <- c("fitted_primary", "fitted_iqr_325", "slow_15", "slow_18")
  first_versions <- labels[labels$rule_version == "1", ]
  inspected <- first_versions$label[match(inspection_ids, first_versions$rule_id)]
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
