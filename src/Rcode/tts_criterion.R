# Fit and pair additive and side-interaction session TTS features.

for (.criterion_source_frame in rev(sys.frames())) {
  if (!is.null(.criterion_source_frame$ofile)) {
    .criterion_source_directory <- dirname(normalizePath(.criterion_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.criterion_source_directory, "block_residual_modeling.R"), local = TRUE)
rm(.criterion_source_frame, .criterion_source_directory)

# Fit each eligible formula once on a single session's saved tuning folds.
#
# Args:
#   session_key: one-row data.frame with character mouse and full session IDs.
#   blocks: data.frame(n_eligible, p) in frozen block order, with character
#     row_id/mouse/session, numeric original block_ix, tts (choices), nrew
#     (previous rewarded trials), right/left side, and integer-valued fold_id.
#     At 0-4 blocks there is no historical fold assignment.
# Returns:
#   list(features, predictions). features has four rows (two formulas x two
#   penalty rules), original-scale coefficients and residual spread, support,
#   slope flags and status/reason/warnings. predictions has one row per block
#   and successful formula/penalty, in input block order, with fitted TTS and
#   observed-minus-fitted residual in choices. Unavailable fits retain typed
#   missing features and emit no predictions. These are in-sample descriptions.
fit_criterion_session <- function(session_key, blocks) {
  validate_criterion_session(session_key, blocks)
  formulas <- c("rewards_plus_side", "rewards_x_side")
  penalties <- BLOCK_RESIDUAL_LAMBDA_CHOICES
  alpha <- 0.5
  feature_rows <- prediction_rows <- vector("list", length(formulas) * length(penalties))
  prediction_columns <- c("row_id", "mouse", "session", "block_ix", "tts", "nrew", "side", "fold_id")
  support <- cbind(criterion_side_support(blocks$nrew[blocks$side == "right"], "right"),
                   criterion_side_support(blocks$nrew[blocks$side == "left"], "left"))

  position <- 0L
  for (formula in formulas) {
    eligibility <- criterion_fit_eligibility(blocks, support, formula)
    fitted <- NULL
    warnings <- character()
    if (eligibility$status == "ok") {
      design <- build_criterion_design(blocks, formula)
      fitted <- tryCatch(fit_block_glmnet_cv(design$x, design$y, alpha, design$fold_id), error = identity)
      if (inherits(fitted, "error")) {
        eligibility <- list(status = "fit_error", reason = conditionMessage(fitted))
        fitted <- NULL
      } else warnings <- fitted$warnings
    }

    for (penalty in penalties) {
      position <- position + 1L
      state <- eligibility
      penalty_warnings <- warnings
      extracted <- NULL
      if (!is.null(fitted)) {
        extracted <- tryCatch(withCallingHandlers(
          summarize_criterion_fit(fitted, design, formula, alpha, penalty),
          warning = function(condition) {
            penalty_warnings <<- c(penalty_warnings, conditionMessage(condition))
            invokeRestart("muffleWarning")
          }
        ), error = identity)
        if (inherits(extracted, "error")) {
          state <- list(status = "fit_error", reason = conditionMessage(extracted))
          extracted <- NULL
        }
      }

      if (is.null(extracted)) {
        summary <- missing_criterion_summary(formula, alpha, penalty, nrow(blocks))
      } else {
        summary <- extracted$summary_df
        prediction <- blocks[, prediction_columns, drop = FALSE]
        prediction$model_formula <- formula
        prediction$lambda_choice <- penalty
        prediction$predicted_tts <- extracted$predicted_tts
        prediction$residual <- unname(extracted$residuals)
        prediction_rows[[position]] <- prediction
      }
      flags <- criterion_slope_flags(summary$right_reward_slope, summary$left_reward_slope)
      feature_rows[[position]] <- cbind(session_key[, c("mouse", "session"), drop = FALSE], summary,
                                        status = state$status, reason = state$reason,
                                        warnings = paste(unique(penalty_warnings), collapse = " | "), flags, support)
    }
  }
  features <- do.call(rbind, feature_rows)
  predictions <- do.call(rbind, prediction_rows)
  if (is.null(predictions)) {
    predictions <- blocks[FALSE, prediction_columns, drop = FALSE]
    predictions$model_formula <- predictions$lambda_choice <- character()
    predictions$predicted_tts <- predictions$residual <- numeric()
  }
  rownames(features) <- rownames(predictions) <- NULL
  list(features = features, predictions = predictions)
}

# Pair the two formulas for each roster session and the same penalty rule.
# Args: features data.frame(4 * n_sessions, p) from fit_criterion_session(),
#   including unavailable rows. Complete keys use character mouse, session,
#   model_formula and lambda_choice. Each session's support is shared.
# Returns: data.frame(2 * n_sessions, p) with shared support, formula fields
#   suffixed _additive/_interaction, signed interaction-minus-additive slope
#   (choices/reward), intercept and SD changes (choices), and slope flag change.
pair_criterion_features <- function(features) {
  key_columns <- c("mouse", "session", "lambda_choice")
  identity_columns <- c(key_columns, "model_formula")
  metrics <- c("average_reward_slope", "average_intercept", "residual_sd")
  support_fields <- c("n_blocks", "n_distinct_nrew", "min_nrew", "max_nrew", "n_zero", "intercept_extrapolated")
  shared <- c("n_valid_blocks", paste0("right_", support_fields), paste0("left_", support_fields))
  require_criterion_columns(features, c(identity_columns, metrics, "status", "slope_pass", shared), "features")
  for (column in identity_columns) require_criterion_ids(features[[column]], column)
  additive_name <- "rewards_plus_side"
  interaction_name <- "rewards_x_side"
  session_count <- nrow(unique(features[, c("mouse", "session"), drop = FALSE]))
  if (anyDuplicated(features[, identity_columns, drop = FALSE]) || nrow(features) != 4L * session_count ||
      !all(features$model_formula %in% c(additive_name, interaction_name)) ||
      !all(features$lambda_choice %in% BLOCK_RESIDUAL_LAMBDA_CHOICES)) {
    stop("Criterion features require one row per session, formula and penalty.", call. = FALSE)
  }

  additive <- features[features$model_formula == additive_name, , drop = FALSE]
  interaction <- features[features$model_formula == interaction_name, , drop = FALSE]
  additive_keys <- additive[, key_columns, drop = FALSE]
  interaction_keys <- interaction[, key_columns, drop = FALSE]
  additive_keys$additive_row <- seq_len(nrow(additive))
  interaction_keys$interaction_row <- seq_len(nrow(interaction))
  paired_keys <- merge(additive_keys, interaction_keys, by = key_columns, sort = FALSE)
  interaction <- interaction[paired_keys$interaction_row[order(paired_keys$additive_row)], , drop = FALSE]
  if (!identical(as.list(additive[shared]), as.list(interaction[shared]))) {
    stop("Additive and interaction rows have inconsistent session support.", call. = FALSE)
  }

  formula_fields <- setdiff(names(features), c(key_columns, shared))
  additive_fields <- additive[, formula_fields, drop = FALSE]
  interaction_fields <- interaction[, formula_fields, drop = FALSE]
  names(additive_fields) <- paste0(formula_fields, "_additive")
  names(interaction_fields) <- paste0(formula_fields, "_interaction")
  paired <- cbind(additive[, c(key_columns, shared), drop = FALSE], additive_fields, interaction_fields)
  available <- additive$status %in% "ok" & interaction$status %in% "ok"
  for (metric in metrics) {
    delta <- interaction[[metric]] - additive[[metric]]
    delta[!available] <- NA_real_
    paired[[paste0("delta_", metric)]] <- delta
  }
  paired$slope_pass_changed <- additive$slope_pass != interaction$slope_pass
  paired$slope_pass_changed[!available] <- NA
  rownames(paired) <- NULL
  paired
}

# Report strict equal-side mean and masking by large side-specific slopes.
# Args: numeric scalar right_slope and left_slope, choices per previous rewarded
#   trial, optionally unavailable. Returns one row with two logical flags and a
#   character label (right, left, or both when the mean passes; NA otherwise).
criterion_slope_flags <- function(right_slope, left_slope) {
  slopes <- stats::setNames(c(right_slope, left_slope), c("right", "left"))
  if (!all(is.finite(slopes))) {
    return(data.frame(slope_pass = NA, slope_pass_with_large_side = NA, large_slope_side = NA_character_))
  }
  pass <- abs((right_slope + left_slope) / 2) < 0.5
  large <- names(slopes)[abs(slopes) >= 0.5]
  pass_with_large <- pass && length(large) > 0L
  side <- NA_character_
  if (pass_with_large) side <- if (length(large) == 2L) "both" else large
  data.frame(slope_pass = pass, slope_pass_with_large_side = pass_with_large, large_slope_side = side)
}

# Validate frozen block identity and numeric inputs without filtering or sorting.
# Args: session_key and blocks as in fit_criterion_session(). Returns NULL or
# errors on malformed data. Physical units and block ordering are unchanged.
validate_criterion_session <- function(session_key, blocks) {
  require_criterion_columns(session_key, c("mouse", "session"), "session_key")
  if (nrow(session_key) != 1L) stop("session_key must have one roster row.", call. = FALSE)
  require_criterion_ids(session_key$mouse, "session_key mouse")
  require_criterion_ids(session_key$session, "session_key session")
  require_criterion_columns(blocks, c("row_id", "mouse", "session", "block_ix", "tts", "nrew", "side", "fold_id"),
                            "criterion blocks")
  for (column in c("row_id", "mouse", "session")) require_criterion_ids(blocks[[column]], column)
  if (any(blocks$mouse != session_key$mouse) || any(blocks$session != session_key$session)) {
    stop("Block identity differs from session_key.", call. = FALSE)
  }
  if (!is.numeric(blocks$block_ix) || any(!is.finite(blocks$block_ix) | blocks$block_ix < 0 |
                                         blocks$block_ix != floor(blocks$block_ix)) ||
      anyDuplicated(blocks$block_ix) || anyDuplicated(blocks$row_id)) {
    stop("Original block_ix and row_id must be unique valid block keys.", call. = FALSE)
  }
  if (!is.numeric(blocks$tts) || any(!is.finite(blocks$tts) | blocks$tts < 0) ||
      !is.numeric(blocks$nrew) || any(!is.finite(blocks$nrew) | blocks$nrew < 0)) {
    stop("tts and nrew must be finite nonnegative numeric values.", call. = FALSE)
  }
  if (!(is.character(blocks$side) || is.factor(blocks$side)) || !all(blocks$side %in% c("right", "left"))) {
    stop("side must be right or left for each criterion block.", call. = FALSE)
  }
  if (nrow(blocks) >= 5L) {
    if (!is.numeric(blocks$fold_id) || any(!is.finite(blocks$fold_id))) {
      stop("fold_id must contain finite numeric labels.", call. = FALSE)
    }
    folds <- sort(unique(blocks$fold_id))
    if (length(folds) < 3L || !all(folds == seq_along(folds))) {
      stop("fold_id must contain consecutive integer labels starting at one, with at least three folds.", call. = FALSE)
    }
  }
  invisible(NULL)
}

# Validate required data.frame column names. Args: table data.frame(n,p),
# columns character vector, label character scalar. Returns NULL or an error.
require_criterion_columns <- function(table, columns, label) {
  if (!is.data.frame(table) || !all(columns %in% names(table))) {
    stop(label, " must be a data.frame with columns ", paste(columns, collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Validate dimensionless key values. Args: ids character(n), label character(1).
# Returns invisible NULL or an error for noncharacter, missing or blank values.
require_criterion_ids <- function(ids, label) {
  if (!is.character(ids) || anyNA(ids) || any(!nzchar(trimws(ids)))) {
    stop(label, " values must be nonmissing, nonblank character IDs.", call. = FALSE)
  }
  invisible(NULL)
}

# Summarize observed support for one side. Args: rewards numeric vector in
# rewarded trials and side one of right/left. Returns a data.frame(1, 6) of
# counts, observed range in rewarded trials, and extrapolation flag (NA if absent).
criterion_side_support <- function(rewards, side) {
  present <- length(rewards) > 0L
  support <- data.frame(n_blocks = length(rewards), n_distinct_nrew = length(unique(rewards)),
                        min_nrew = if (present) min(rewards) else NA_real_,
                        max_nrew = if (present) max(rewards) else NA_real_,
                        n_zero = sum(rewards == 0),
                        intercept_extrapolated = if (present) !any(rewards == 0) else NA)
  names(support) <- paste0(side, "_", names(support))
  support
}

# Decide whether each formula can be fit. Args: eligible block data.frame with
# tts in choices, one-row side support table, and formula character(1).
# Returns list(status, reason), both character scalars.
criterion_fit_eligibility <- function(blocks, support, formula) {
  if (nrow(blocks) < 5L) return(list(status = "insufficient_blocks", reason = "Fewer than five eligible blocks."))
  if (length(unique(blocks$tts)) < 2L) return(list(status = "constant_response", reason = "TTS does not vary."))
  if (support$right_n_blocks == 0L || support$left_n_blocks == 0L) {
    return(list(status = "missing_side", reason = "Both sides must have eligible blocks."))
  }
  sides_vary <- c(support$right_n_distinct_nrew, support$left_n_distinct_nrew) >= 2L
  if (formula == "rewards_plus_side" && !any(sides_vary)) {
    return(list(status = "insufficient_side_variation", reason = "The additive fit needs reward variation within either side."))
  }
  if (formula == "rewards_x_side" && !all(sides_vary)) {
    return(list(status = "insufficient_side_variation", reason = "The interaction fit needs reward variation within both sides."))
  }
  list(status = "ok", reason = "")
}

# Build the original-order keyed right-reference matrix and vectors.
# Args: validated blocks data.frame(n,p), formula character(1) as above.
# Returns list(x double matrix(n,2 or 3), y numeric(n), fold_id integer(n)),
# all named by row_id. Response is choices, rewards are previous rewarded trials.
build_criterion_design <- function(blocks, formula) {
  left <- as.numeric(blocks$side == "left")
  x <- cbind(prev_n_rewarded = blocks$nrew, block_sideleft = left)
  expected <- c("prev_n_rewarded", "block_sideleft")
  if (formula == "rewards_x_side") {
    x <- cbind(x, `prev_n_rewarded:block_sideleft` = blocks$nrew * left)
    expected <- c(expected, "prev_n_rewarded:block_sideleft")
  }
  rownames(x) <- blocks$row_id
  y <- stats::setNames(as.numeric(blocks$tts), blocks$row_id)
  fold_id <- stats::setNames(as.integer(blocks$fold_id), blocks$row_id)
  if (!identical(colnames(x), expected) || !identical(rownames(x), names(y)) ||
      !identical(names(y), names(fold_id))) {
    stop("Criterion design columns or block order differ from the keyed response and folds.", call. = FALSE)
  }
  list(x = x, y = y, fold_id = fold_id)
}

# Check the selected penalty and every required coefficient before extraction.
# Args: fitted legacy cv.glmnet wrapper, design keyed x/y/folds, formula and
# penalty character scalars and alpha numeric(1). Returns legacy summary and
# residuals plus fitted TTS, in original choice and reward units.
summarize_criterion_fit <- function(fitted, design, formula, alpha, penalty) {
  if (!identical(fitted$x, design$x)) stop("Fitted design changed block alignment.", call. = FALSE)
  lambda <- fitted$fit[[penalty]]
  if (!is.numeric(lambda) || length(lambda) != 1L || !is.finite(lambda) || lambda < 0) {
    stop("Selected penalty has no finite lambda.", call. = FALSE)
  }
  coefficients <- as.matrix(stats::coef(fitted$fit, s = penalty))
  requested <- c("(Intercept)", colnames(design$x))
  missing_terms <- setdiff(requested, rownames(coefficients))
  if (length(missing_terms)) {
    stop("Missing requested coefficient term(s): ", paste(missing_terms, collapse = ", "), call. = FALSE)
  }
  if (!is.numeric(coefficients) || ncol(coefficients) != 1L || !identical(rownames(coefficients), requested) ||
      any(!is.finite(coefficients[requested, 1L]))) {
    stop("Selected penalty has invalid coefficient terms or values.", call. = FALSE)
  }
  extracted <- summarize_block_glmnet_fit(fitted, design, formula, "elastic_net", alpha, penalty)
  extracted$predicted_tts <- unname(design$y - extracted$residuals)
  numeric_summary <- extracted$summary_df[vapply(extracted$summary_df, is.numeric, logical(1))]
  if (length(extracted$predicted_tts) != length(design$y) || any(!is.finite(extracted$predicted_tts)) ||
      any(!is.finite(extracted$residuals)) || any(!is.finite(unlist(numeric_summary)))) {
    stop("Selected penalty produced nonfinite predictions or feature estimates.", call. = FALSE)
  }
  extracted
}

# Return a one-row typed legacy-shaped missing summary. Args: formula/penalty
# character IDs, alpha scalar and n_valid integer count. Estimate fields are
# numeric NA in their original coefficient and trial units.
missing_criterion_summary <- function(formula, alpha, penalty, n_valid) {
  summary <- missing_summary_row(formula, "elastic_net", alpha, penalty, n_valid)
  estimate_columns <- setdiff(names(summary), c("model_formula", "model_type", "lambda_choice", "alpha", "n_valid_blocks"))
  summary[estimate_columns] <- NA_real_
  summary
}
