# Acceptance tests for session-level TTS criterion fitting and pairing.

# Return the absolute src/Rcode directory as a character scalar.
get_tts_criterion_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Build a seeded session with both sides and independently shuffled rows/folds.
# Args: slope_difference numeric(1), signed left-minus-right slope in choices
#   per previous rewarded trial; seed integer(1). Returns list(key, blocks).
#   key is a one-row mouse/session table. blocks has 72 original block rows,
#   TTS in choices, nrew in previous rewards, and integer fold identifiers.
make_tts_criterion_fixture <- function(slope_difference = 1.2, seed = 419L) {
  set.seed(seed)
  grid <- expand.grid(reward = 0:5, side = c("right", "left"), repetition = 1:6,
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  left <- grid$side == "left"
  reward <- grid$reward + as.integer(left)
  count <- nrow(grid)
  key <- data.frame(mouse = "synthetic_mouse", session = "synthetic_session")
  block_ix <- 2L * seq_len(count)
  blocks <- data.frame(row_id = paste(key$mouse, key$session, block_ix, sep = "::"),
                       mouse = key$mouse, session = key$session, block_ix = block_ix,
                       tts = 12 + 0.65 * reward + 2.5 * left + slope_difference * reward * left +
                         stats::rnorm(count, sd = 0.18),
                       nrew = reward, side = factor(grid$side, levels = c("left", "right")),
                       fold_id = sample(rep(1:6, length.out = count)))
  list(key = key, blocks = blocks[sample.int(count), , drop = FALSE])
}

# Build an independent numeric 0/1 design in the original row order.
# Args: blocks fixture data.frame(n_blocks, p), interaction logical(1).
# Returns numeric(n_blocks, 2 or 3), right = 0 and left = 1, reward terms in
# previous rewarded trials and side unitless, with original row-ID names.
direct_tts_criterion_design <- function(blocks, interaction) {
  x <- cbind(prev_n_rewarded = blocks$nrew, block_sideleft = as.numeric(blocks$side == "left"))
  if (interaction) x <- cbind(x, `prev_n_rewarded:block_sideleft` = x[, 1L] * x[, 2L])
  rownames(x) <- blocks$row_id
  x
}

# Independently fit both Gaussian CV paths and return them by formula name.
# Args: blocks fixture data.frame with reward counts and TTS in choices.
# Returns named list of two cv.glmnet objects, retaining fitted trial units.
direct_tts_criterion_fits <- function(blocks) {
  model_formula <- c("rewards_plus_side", "rewards_x_side")
  results <- stats::setNames(vector("list", 2L), model_formula)
  for (formula in model_formula) {
    x <- direct_tts_criterion_design(blocks, interaction = formula == "rewards_x_side")
    results[[formula]] <- glmnet::cv.glmnet(x, blocks$tts, foldid = blocks$fold_id, family = "gaussian",
                                           alpha = 0.5, standardize = TRUE, keep = TRUE, parallel = FALSE,
                                           grouped = min(table(blocks$fold_id)) >= 3L)
  }
  results
}

# Return the main historical numeric summary columns in stable order.
# Input: none. Returns character column names; coefficients are original scale.
tts_criterion_numeric_columns <- function() {
  c("lambda_value", "coefficient_intercept", "coefficient_prev_n_rewarded", "coefficient_block_side_left",
    "coefficient_prev_n_rewarded_block_side_left", "right_intercept", "left_intercept", "average_intercept",
    "right_reward_slope", "left_reward_slope", "average_reward_slope", "side_intercept_delta_left_minus_right",
    "side_reward_slope_delta_left_minus_right", "residual_sd")
}

# Require the full two-formula/two-penalty feature grid and keyed prediction schema.
# Args: result from fit_criterion_session(), key one-row data.frame, n_blocks
#   integer(1) count of eligible original blocks. Returns invisible NULL.
check_tts_criterion_tables <- function(result, key, n_blocks) {
  features <- result$features
  predictions <- result$predictions
  feature_columns <- c("mouse", "session", "model_formula", "lambda_choice", "n_valid_blocks", "status",
                       "reason", "warnings", "slope_pass", "slope_pass_with_large_side", "large_slope_side",
                       tts_criterion_numeric_columns())
  prediction_columns <- c("mouse", "session", "row_id", "block_ix", "tts", "nrew", "side", "fold_id",
                          "model_formula", "lambda_choice", "predicted_tts", "residual")
  stopifnot(is.data.frame(features), is.data.frame(predictions),
            all(feature_columns %in% names(features)), all(prediction_columns %in% names(predictions)),
            nrow(features) == 4L, all(features$mouse == key$mouse), all(features$session == key$session),
            all(features$n_valid_blocks == n_blocks),
            !anyDuplicated(features[, c("model_formula", "lambda_choice")]),
            setequal(features$model_formula, c("rewards_plus_side", "rewards_x_side")),
            setequal(features$lambda_choice, c("lambda.min", "lambda.1se")),
            is.character(features$reason), is.character(features$warnings),
            all(vapply(features[tts_criterion_numeric_columns()], is.numeric, logical(1))),
            is.logical(features$slope_pass), is.logical(features$slope_pass_with_large_side),
            is.character(features$large_slope_side), is.character(predictions$row_id),
            all(vapply(predictions[c("block_ix", "tts", "nrew", "fold_id", "predicted_tts", "residual")],
                       is.numeric, logical(1))))
  invisible(NULL)
}

# Check one fitted penalty against direct coefficient, prediction and SD values.
# Args: result list from fit_criterion_session(), blocks data.frame(n,p), direct
#   cv.glmnet oracle, formula and penalty character scalar IDs. Returns NULL.
# TTS and residuals are in choices; slopes are choices per rewarded trial.
check_direct_tts_criterion_summary <- function(result, blocks, model, formula, penalty) {
  feature <- result$features[result$features$model_formula == formula & result$features$lambda_choice == penalty, ]
  prediction <- result$predictions[result$predictions$model_formula == formula &
                                     result$predictions$lambda_choice == penalty, ]
  interaction <- formula == "rewards_x_side"
  x <- direct_tts_criterion_design(blocks, interaction)
  coefficients <- as.matrix(stats::coef(model, s = penalty))
  intercept <- coefficients["(Intercept)", 1L]
  slope <- coefficients["prev_n_rewarded", 1L]
  offset <- coefficients["block_sideleft", 1L]
  difference <- if (interaction) coefficients["prev_n_rewarded:block_sideleft", 1L] else 0
  fitted <- as.numeric(stats::predict(model, newx = x, s = penalty))
  residual <- blocks$tts - fitted
  sample_sd <- sqrt(sum((residual - mean(residual))^2) / (length(residual) - 1L))
  expected <- c(model[[penalty]], intercept, slope, offset, difference,
                intercept, intercept + offset, intercept + offset / 2,
                slope, slope + difference, slope + difference / 2, offset, difference, sample_sd)
  actual <- unlist(feature[tts_criterion_numeric_columns()], use.names = FALSE)
  stopifnot(nrow(feature) == 1L, feature$status == "ok",
            isTRUE(all.equal(actual, expected, tolerance = 1e-10)),
            identical(prediction$row_id, blocks$row_id), identical(prediction$mouse, blocks$mouse),
            identical(prediction$session, blocks$session), all(prediction$block_ix == blocks$block_ix),
            all(prediction$fold_id == blocks$fold_id), all(prediction$tts == blocks$tts), all(prediction$nrew == blocks$nrew),
            identical(as.character(prediction$side), as.character(blocks$side)),
            isTRUE(all.equal(prediction$predicted_tts, fitted, tolerance = 1e-10)),
            isTRUE(all.equal(prediction$residual, residual, tolerance = 1e-10)),
            isTRUE(feature$slope_pass == (abs(slope + difference / 2) < 0.5)))
  invisible(NULL)
}

# Fit each formula once and check the exact rows supplied to the legacy fitter.
# Args: module sourced criterion environment, fixture list, direct named fits.
# Returns the criterion result list, with quantities in original trial units.
test_tts_criterion_keyed_fits <- function(module, fixture, direct) {
  old_options <- options(contrasts = c("contr.sum", "contr.poly"))
  original_fit <- module$fit_block_glmnet_cv
  on.exit({
    options(old_options)
    module$fit_block_glmnet_cv <- original_fit
  })
  calls <- list()
  module$fit_block_glmnet_cv <- function(x, y, alpha, fold_id, lambda = NULL) {
    calls[[length(calls) + 1L]] <<- list(x = x, y = y, alpha = alpha, fold_id = fold_id)
    original_fit(x, y, alpha, fold_id, lambda)
  }
  blocks <- fixture$blocks
  result <- module$fit_criterion_session(fixture$key, blocks)
  check_tts_criterion_tables(result, fixture$key, nrow(blocks))
  stopifnot(length(calls) == 2L, setequal(vapply(calls, function(call) ncol(call$x), integer(1)), c(2L, 3L)),
            nrow(result$predictions) == 4L * nrow(blocks))
  for (call in calls) {
    expected <- direct_tts_criterion_design(blocks, ncol(call$x) == 3L)
    stopifnot(isTRUE(all.equal(call$x, expected, tolerance = 0)),
              identical(names(call$y), blocks$row_id), identical(names(call$fold_id), blocks$row_id),
              identical(unname(call$y), blocks$tts), identical(as.integer(call$fold_id), blocks$fold_id),
              call$alpha == 0.5)
  }
  for (formula in names(direct)) {
    for (penalty in c("lambda.min", "lambda.1se")) {
      check_direct_tts_criterion_summary(result, blocks, direct[[formula]], formula, penalty)
    }
  }
  features <- result$features
  stopifnot(all(features$right_n_blocks == 36L), all(features$left_n_blocks == 36L),
            all(features$right_n_distinct_nrew == 6L), all(features$left_n_distinct_nrew == 6L),
            all(features$right_min_nrew == 0), all(features$right_max_nrew == 5),
            all(features$left_min_nrew == 1), all(features$left_max_nrew == 6),
            all(features$right_n_zero == 6L), all(features$left_n_zero == 0L),
            all(!features$right_intercept_extrapolated), all(features$left_intercept_extrapolated))
  result
}

# Require a validation error matching the expected field without fitting it.
# Args: expression unevaluated in the caller, pattern character(1) regex.
# Returns invisible NULL.
expect_tts_criterion_error <- function(expression, pattern) {
  failure <- tryCatch(eval(substitute(expression), parent.frame()), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Exercise malformed sides and nonfinite modeling inputs. Args: module/fixture
# as in test_tts_criterion_keyed_fits(). Returns invisible NULL.
test_tts_criterion_invalid_inputs <- function(module, fixture) {
  blocks <- fixture$blocks
  bad_side <- blocks
  bad_side$side <- as.character(bad_side$side)
  bad_side$side[1L] <- "center"
  expect_tts_criterion_error(module$fit_criterion_session(fixture$key, bad_side), "side")
  bad_tts <- blocks
  bad_tts$tts[1L] <- NaN
  expect_tts_criterion_error(module$fit_criterion_session(fixture$key, bad_tts), "tts|finite")
  bad_reward <- blocks
  bad_reward$nrew[1L] <- Inf
  expect_tts_criterion_error(module$fit_criterion_session(fixture$key, bad_reward), "nrew|reward|finite")
  invisible(NULL)
}

# Ensure a missing requested coefficient is a fit error while additive fits work.
# Args: module and fixture. Returns invisible NULL. The test mutates only a
# fresh synthetic fit object, leaving the legacy coefficient helper intact.
test_tts_criterion_missing_coefficient <- function(module, fixture) {
  original_fit <- module$fit_block_glmnet_cv
  on.exit(module$fit_block_glmnet_cv <- original_fit)
  module$fit_block_glmnet_cv <- function(x, y, alpha, fold_id, lambda = NULL) {
    result <- original_fit(x, y, alpha, fold_id, lambda)
    if (ncol(x) == 3L) {
      beta <- result$fit$glmnet.fit$beta
      rownames(beta)[rownames(beta) == "prev_n_rewarded:block_sideleft"] <- "unexpected_term"
      result$fit$glmnet.fit$beta <- beta
      stopifnot(!"prev_n_rewarded:block_sideleft" %in% rownames(stats::coef(result$fit, s = "lambda.min")))
    }
    result
  }
  result <- module$fit_criterion_session(fixture$key, fixture$blocks)
  check_tts_criterion_tables(result, fixture$key, nrow(fixture$blocks))
  additive <- result$features$model_formula == "rewards_plus_side"
  stopifnot(all(result$features$status[additive] == "ok"), all(result$features$status[!additive] == "fit_error"),
            all(grepl("coefficient|term", result$features$reason[!additive], ignore.case = TRUE)),
            all(result$features$coefficient_prev_n_rewarded_block_side_left[additive] == 0),
            all(is.na(result$features$coefficient_prev_n_rewarded_block_side_left[!additive])),
            all(result$predictions$model_formula == "rewards_plus_side"),
            nrow(result$predictions) == 2L * nrow(fixture$blocks))
  invisible(NULL)
}

# Check each kind of unavailable fit retains typed feature rows with no predictions.
# Args: module and fixture. Returns the result with only the additive fit allowed.
test_tts_criterion_estimability <- function(module, fixture) {
  blocks <- fixture$blocks
  one_varying <- blocks
  one_varying$nrew[one_varying$side == "left"] <- 2
  partial <- module$fit_criterion_session(fixture$key, one_varying)
  check_tts_criterion_tables(partial, fixture$key, nrow(blocks))
  interaction <- partial$features$model_formula == "rewards_x_side"
  stopifnot(all(partial$features$status[!interaction] == "ok"),
            all(partial$features$status[interaction] == "insufficient_side_variation"),
            all(partial$predictions$model_formula == "rewards_plus_side"),
            nrow(partial$predictions) == 2L * nrow(blocks))

  neither_varies <- blocks
  neither_varies$nrew <- ifelse(neither_varies$side == "left", 2, 1)
  one_side <- blocks
  one_side$side <- "right"
  constant_tts <- blocks
  constant_tts$tts <- 2
  short <- blocks[1:4, , drop = FALSE]
  short$fold_id <- NA_integer_
  examples <- list(insufficient_side_variation = neither_varies, missing_side = one_side,
                   constant_response = constant_tts, insufficient_blocks = short)
  for (status in names(examples)) {
    input <- examples[[status]]
    result <- module$fit_criterion_session(fixture$key, input)
    check_tts_criterion_tables(result, fixture$key, nrow(input))
    stopifnot(all(result$features$status == status), all(nzchar(result$features$reason)),
              all(is.na(as.matrix(result$features[tts_criterion_numeric_columns()]))),
              all(is.na(result$features$slope_pass)), all(is.na(result$features$slope_pass_with_large_side)),
              all(is.na(result$features$large_slope_side)), nrow(result$predictions) == 0L)
  }
  empty <- module$fit_criterion_session(fixture$key, blocks[FALSE, , drop = FALSE])
  check_tts_criterion_tables(empty, fixture$key, 0L)
  stopifnot(all(empty$features$status == "insufficient_blocks"), nrow(empty$predictions) == 0L)
  partial
}

# Check strict thresholds and cancellation using exact signed input slopes.
# Args: module criterion environment. Returns invisible NULL. Values are
# choices per previous rewarded trial, and epsilon preserves unrounded tests.
test_tts_criterion_slope_flags <- function(module) {
  epsilon <- 1e-8
  right <- c(0.5, -0.5, 0.5 - epsilon, -0.5 + epsilon, 0.5 + epsilon, -0.5 - epsilon,
             0.5, 0, -0.7, NA_real_)
  left <- c(0.5, -0.5, 0.5 - epsilon, -0.5 + epsilon, 0.5 + epsilon, -0.5 - epsilon,
            0, -0.5, 0.7, 0)
  expected_pass <- c(FALSE, FALSE, TRUE, TRUE, FALSE, FALSE, TRUE, TRUE, TRUE, NA)
  expected_large <- c(FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE, TRUE, TRUE, NA)
  expected_side <- c(rep(NA_character_, 6L), "right", "left", "both", NA_character_)
  for (index in seq_along(right)) {
    flags <- module$criterion_slope_flags(right[index], left[index])
    stopifnot(identical(flags$slope_pass, expected_pass[index]),
              identical(flags$slope_pass_with_large_side, expected_large[index]),
              identical(flags$large_slope_side, expected_side[index]))
  }
  invisible(NULL)
}

# Check interaction-minus-additive differences and unavailable matched estimates.
# Args: module, complete and partial feature data.frames from the previous tests.
# Returns invisible NULL. Slope/intercept/SD differences preserve their units.
test_tts_criterion_pairs <- function(module, complete, partial) {
  partial$session <- "synthetic_other_session"
  features <- rbind(complete, partial)
  features <- features[rev(seq_len(nrow(features))), , drop = FALSE]
  pair <- module$pair_criterion_features(features)
  stopifnot(is.data.frame(pair), nrow(pair) == 4L, !anyDuplicated(pair[, c("mouse", "session", "lambda_choice")]),
            all(c("status_additive", "status_interaction", "reason_interaction", "slope_pass_additive",
                  "slope_pass_interaction", "slope_pass_changed", "delta_average_reward_slope",
                  "delta_average_intercept", "delta_residual_sd", "right_n_blocks", "left_n_blocks") %in% names(pair)),
            !any(c("right_n_blocks_additive", "right_n_blocks_interaction") %in% names(pair)))
  metrics <- c("average_reward_slope", "average_intercept", "residual_sd")
  complete_pair <- pair[pair$session == complete$session[1L], ]
  stopifnot(nrow(complete_pair) == 2L)
  for (penalty in c("lambda.min", "lambda.1se")) {
    selected <- complete[complete$lambda_choice == penalty, ]
    additive <- selected[selected$model_formula == "rewards_plus_side", ]
    interaction <- selected[selected$model_formula == "rewards_x_side", ]
    row <- complete_pair[complete_pair$lambda_choice == penalty, ]
    stopifnot(nrow(row) == 1L, all(row$right_n_blocks == additive$right_n_blocks),
              row$slope_pass_changed == (interaction$slope_pass != additive$slope_pass))
    for (metric in metrics) {
      stopifnot(isTRUE(all.equal(row[[paste0(metric, "_additive")]], additive[[metric]])),
                isTRUE(all.equal(row[[paste0(metric, "_interaction")]], interaction[[metric]])),
                isTRUE(all.equal(row[[paste0("delta_", metric)]], interaction[[metric]] - additive[[metric]])))
    }
  }
  missing_pair <- pair[pair$session == partial$session[1L], ]
  stopifnot(nrow(missing_pair) == 2L, all(missing_pair$status_additive == "ok"),
            all(missing_pair$status_interaction == "insufficient_side_variation"),
            all(is.finite(missing_pair$average_reward_slope_additive)),
            all(is.na(missing_pair$average_reward_slope_interaction)),
            all(is.na(missing_pair$delta_average_reward_slope)), all(is.na(missing_pair$delta_average_intercept)),
            all(is.na(missing_pair$delta_residual_sd)), all(is.na(missing_pair$slope_pass_changed)))
  invisible(NULL)
}

rcode_root <- get_tts_criterion_test_root()
stopifnot(requireNamespace("glmnet", quietly = TRUE))
interaction_fixture <- make_tts_criterion_fixture()
parallel_fixture <- make_tts_criterion_fixture(slope_difference = 0, seed = 87L)
last_fold <- which(parallel_fixture$blocks$fold_id == 6L)
parallel_fixture$blocks$fold_id[last_fold[-(1:2)]] <- 5L
interaction_direct <- direct_tts_criterion_fits(interaction_fixture$blocks)
parallel_direct <- direct_tts_criterion_fits(parallel_fixture$blocks)
stopifnot(abs(stats::coef(interaction_direct$rewards_x_side, s = "lambda.min")["prev_n_rewarded:block_sideleft", 1L]) > 0.5,
          min(table(parallel_fixture$blocks$fold_id)) == 2L)

module <- new.env(parent = globalenv())
implementation <- file.path(rcode_root, "tts_criterion.R")
if (file.exists(implementation)) source(implementation, local = module)
required <- c("fit_criterion_session", "pair_criterion_features", "criterion_slope_flags")
missing <- required[!vapply(required, exists, logical(1), envir = module, mode = "function", inherits = FALSE)]
if (length(missing)) stop("Missing TTS criterion functions: ", paste(missing, collapse = ", "), call. = FALSE)

complete <- test_tts_criterion_keyed_fits(module, interaction_fixture, interaction_direct)
test_tts_criterion_keyed_fits(module, parallel_fixture, parallel_direct)
test_tts_criterion_invalid_inputs(module, interaction_fixture)
test_tts_criterion_missing_coefficient(module, interaction_fixture)
partial <- test_tts_criterion_estimability(module, interaction_fixture)
test_tts_criterion_slope_flags(module)
test_tts_criterion_pairs(module, complete$features, partial$features)
cat("All TTS criterion session fit and pairing tests passed.\n")
