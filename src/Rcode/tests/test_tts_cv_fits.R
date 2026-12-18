# Acceptance tests for training-only TTS regression and fit diagnostics.

# Return the absolute path to src/Rcode as a character scalar.
get_tts_cv_fit_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Return a named character vector of the seven canonical formula strings.
# Input: no arguments. Predictors are previous reward counts and correct side.
expected_tts_cv_formulas <- function() {
  c(M1 = "tts ~ nrew * side + (nrew * side | session)",
    M2 = "tts ~ nrew + side + (nrew * side | session)",
    M3 = "tts ~ nrew + side + (nrew + side | session)",
    M4 = "tts ~ nrew + side + (nrew * side | mouse/session)",
    M5 = "tts ~ nrew * side",
    M6 = "tts ~ nrew + side + (1 | mouse) + (nrew * side | mouse:session)",
    M7 = "tts ~ nrew + side + (nrew + side | mouse) + (nrew * side | mouse:session)")
}

# Generate a balanced training/holdout pair with independent mouse/session effects.
# Args: seed integer(1). Returns list(train, test), each a block data.frame with
#   original session-local block_ix, globally unique row_id, side and group keys,
#   tts in choices, and nrew in previous rewarded trials. The test includes the
#   last replicate of each reward/side pair in reverse input order.
make_tts_cv_fit_fixture <- function(seed = 260L) {
  set.seed(seed)
  grid <- expand.grid(side = c("right", "left"), nrew = 1:4, replicate = 1:6,
                      session_index = 1:4, mouse_index = 1:10,
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  mouse <- paste0("mouse_", grid$mouse_index)
  session <- paste0(mouse, "_session_", grid$session_index)
  session_number <- (grid$mouse_index - 1L) * 4L + grid$session_index
  design <- cbind(1, grid$nrew, grid$side == "left", grid$nrew * (grid$side == "left"))
  mouse_effects <- sweep(matrix(stats::rnorm(40L), nrow = 10L), 2L, c(2.2, 0.6, 1.8, 0.4), "*")
  session_effects <- sweep(matrix(stats::rnorm(160L), nrow = 40L), 2L, c(1.8, 0.4, 1.3, 0.5), "*")
  tts <- drop(design %*% c(35, 2, 3, 0)) +
    rowSums(design * mouse_effects[grid$mouse_index, ]) +
    rowSums(design * session_effects[session_number, ]) + stats::rnorm(nrow(grid), sd = 0.65)
  block_ix <- rep(seq_len(48L), times = 40L)
  blocks <- data.frame(row_id = paste(mouse, session, block_ix, sep = "::"),
                       mouse = mouse, session = session, block_ix = block_ix,
                       nrew = grid$nrew, side = factor(grid$side, levels = c("left", "right")),
                       tts = pmax(0, round(tts)))
  list(train = blocks[grid$replicate < 6L, ], test = blocks[rev(which(grid$replicate == 6L)), ])
}

# Create a reproducible random-effects boundary case with equal responses for
# each side/reward design repeated in every session. No between-session signal.
# Args: split from make_tts_cv_fit_fixture() with block_ix local to each session.
# Returns: the same train/test tables, with tts recomputed in choices.
make_tts_cv_singular_fixture <- function(split) {
  for (name in c("train", "test")) {
    blocks <- split[[name]]
    replicate_offset <- (blocks$block_ix - 1L) %/% 8L - 3L
    blocks$tts <- 25 + 2 * blocks$nrew + 3 * (blocks$side == "left") + 2 * replicate_offset
    split[[name]] <- blocks
  }
  split
}

# Fit the training rows directly with the relevant official regression API.
# Args: train prepared data.frame(n_train, p) with TTS in choices, previous
#   rewards in trials and group keys; model_id character(1), one of M1 through M7.
# Returns: stats lm for M5 or lme4 lmerMod fit by maximum likelihood.
direct_tts_cv_fit <- function(train, model_id) {
  formula <- stats::as.formula(expected_tts_cv_formulas()[[model_id]], env = baseenv())
  train$side <- factor(as.character(train$side), levels = c("right", "left"))
  rownames(train) <- train$row_id
  contrasts <- list(side = stats::contr.treatment(c("right", "left")))
  if (model_id == "M5") {
    return(stats::lm(formula, data = train, contrasts = contrasts, na.action = stats::na.fail))
  }
  suppressMessages(lme4::lmer(formula, data = train, REML = FALSE, na.action = stats::na.fail,
                              contrasts = contrasts,
                              control = lme4::lmerControl(check.rankX = "stop.deficient")))
}

# Check all seven exact formulas and the shared legacy M1-M4 formula contract.
# Args: no arguments. Returns the production named list of seven R formulas.
test_tts_cv_candidate_formulas <- function() {
  expected <- expected_tts_cv_formulas()
  formulas <- tts_cv_candidate_formulas()
  stopifnot(is.list(formulas), identical(names(formulas), names(expected)))
  for (model_id in names(expected)) {
    formula <- formulas[[model_id]]
    stopifnot(inherits(formula, "formula"),
              identical(paste(deparse(formula), collapse = " "), expected[[model_id]]))
  }
  formulas
}

# Check the one-row-per-test-block identity and diagnostics schema.
# Args: result named fit list, test data.frame(n_test, p) in fixture units,
#   model_id character(1), fold integer(1). Returns prediction rows in test order.
check_tts_cv_fit_table_keys <- function(result, test, model_id, fold) {
  stopifnot(all(c("predictions", "diagnostics", "variance_components") %in% names(result)))
  predictions <- result$predictions
  diagnostics <- result$diagnostics
  variance <- result$variance_components
  prediction_columns <- c("row_id", "mouse", "session", "block_ix", "nrew", "side", "fold", "model_id",
                          "observed_tts", "predicted_tts", "residual", "squared_error", "status")
  diagnostic_columns <- c("model_id", "fold", "status", "fixed_rank", "optimizer_code", "converged",
                           "singular", "gradient_check", "gradient_check_reason", "hessian_check",
                           "hessian_check_reason", "n_parameters", "residual_scale")
  variance_columns <- c("model_id", "fold", "grp", "var1", "var2", "vcov", "sdcor")
  stopifnot(is.data.frame(predictions), all(prediction_columns %in% names(predictions)),
            is.data.frame(diagnostics), all(diagnostic_columns %in% names(diagnostics)),
            is.data.frame(variance), all(variance_columns %in% names(variance)),
            nrow(diagnostics) == 1L, diagnostics$model_id == model_id, diagnostics$fold == fold,
            all(variance$model_id == model_id), all(variance$fold == fold),
            nrow(predictions) == nrow(test), !anyDuplicated(predictions$row_id),
            setequal(predictions$row_id, test$row_id))
  predictions <- predictions[match(test$row_id, predictions$row_id), ]
  stopifnot(identical(predictions$mouse, test$mouse), identical(predictions$session, test$session),
            all(predictions$block_ix == test$block_ix), all(predictions$nrew == test$nrew),
            identical(as.character(predictions$side), as.character(test$side)),
            all(predictions$fold == fold), all(predictions$model_id == model_id),
            all(predictions$observed_tts == test$tts))
  predictions
}

# Compare successful CV fits against direct training-only regression predictions.
# Args: split list of fixture train/test data.frames, formulas named R formula
#   list, direct_fits named lm/lmerMod list. Values use the original trial scale.
# Returns invisible NULL if fit predictions, scores and diagnostics agree.
test_tts_cv_direct_predictions <- function(split, formulas, direct_fits) {
  for (model_id in names(direct_fits)) {
    direct_fit <- direct_fits[[model_id]]
    result <- fit_tts_cv_fold(split$train, split$test, model_id, formulas[[model_id]], 2L)
    predictions <- check_tts_cv_fit_table_keys(result, split$test, model_id, 2L)
    test <- split$test
    test$side <- factor(as.character(test$side), levels = c("right", "left"))
    if (model_id == "M5") {
      direct <- stats::predict(direct_fit, newdata = test)
      stopifnot(all(result$variance_components$grp == "Residual"),
                result$diagnostics$gradient_check == "inapplicable",
                result$diagnostics$hessian_check == "inapplicable")
    } else {
      direct <- stats::predict(direct_fit, newdata = test, re.form = NULL, allow.new.levels = FALSE)
      population <- stats::predict(direct_fit, newdata = test, re.form = NA, allow.new.levels = FALSE)
      stopifnot(any(abs(direct - population) > 0.1))
      expected_variance <- as.data.frame(lme4::VarCorr(direct_fit))
      actual_variance <- result$variance_components
      expected_key <- with(expected_variance, paste(grp, var1, var2, sep = "::"))
      actual_key <- with(actual_variance, paste(grp, var1, var2, sep = "::"))
      stopifnot(!anyDuplicated(actual_key), setequal(actual_key, expected_key))
      actual_variance <- actual_variance[match(expected_key, actual_key), ]
      stopifnot(isTRUE(all.equal(actual_variance$vcov, expected_variance$vcov, tolerance = 1e-8)),
                isTRUE(all.equal(actual_variance$sdcor, expected_variance$sdcor, tolerance = 1e-8)))
    }
    diagnostics <- result$diagnostics
    residual <- test$tts - unname(direct)
    expected_rank <- if (model_id %in% c("M1", "M5")) 4L else 3L
    stopifnot(isTRUE(diagnostics$converged),
              diagnostics$fixed_rank == expected_rank,
              !grepl("^the .*nobars.* moved to the reformulas package", diagnostics$message),
              all(predictions$status %in% c("ok", "warning", "singular")),
              diagnostics$n_parameters == attr(stats::logLik(direct_fit), "df"),
              isTRUE(all.equal(diagnostics$residual_scale, stats::sigma(direct_fit), tolerance = 1e-8)),
              isTRUE(all.equal(predictions$predicted_tts, unname(direct), tolerance = 1e-8)),
              isTRUE(all.equal(predictions$residual, residual, tolerance = 1e-8)),
              isTRUE(all.equal(predictions$squared_error, residual^2, tolerance = 1e-8)))

    if (model_id == "M4") {
      grouping_levels <- unique(result$variance_components$grp)
      stopifnot("mouse" %in% grouping_levels,
                any(grouping_levels %in% c("session:mouse", "mouse:session")),
                diagnostics$optimizer_code == 0L, identical(diagnostics$singular, FALSE),
                diagnostics$gradient_check == "skipped", diagnostics$hessian_check == "skipped",
                grepl("param|theta|npar", diagnostics$gradient_check_reason, ignore.case = TRUE),
                grepl("param|theta|npar", diagnostics$hessian_check_reason, ignore.case = TRUE))
    }
    if (model_id == "M3") {
      stopifnot(identical(diagnostics$singular, FALSE), diagnostics$gradient_check == "ran",
                diagnostics$hessian_check == "ran")
    }
  }
  invisible(NULL)
}

# Perturb only held-out TTS and check fits are insulated from the held-out response.
# Args: split named train/test data.frames, formulas named list of formulas.
# Returns invisible NULL. Test outcomes and residual changes are in choices.
test_tts_cv_no_test_outcome_leakage <- function(split, formulas) {
  changed <- split$test
  change <- 100L + seq_len(nrow(changed))
  changed$tts <- changed$tts + change
  for (model_id in c("M1", "M5")) {
    original <- fit_tts_cv_fold(split$train, split$test, model_id, formulas[[model_id]], 4L)
    perturbed <- fit_tts_cv_fold(split$train, changed, model_id, formulas[[model_id]], 4L)
    before <- check_tts_cv_fit_table_keys(original, split$test, model_id, 4L)
    after <- check_tts_cv_fit_table_keys(perturbed, changed, model_id, 4L)
    stopifnot(all(is.finite(before$predicted_tts)),
              identical(before$predicted_tts, after$predicted_tts),
              isTRUE(all.equal(after$residual - before$residual, as.numeric(change))))
  }
  invisible(NULL)
}

# Check full-rank singular fits still predict and label skipped derivative checks.
# Args: split from make_tts_cv_singular_fixture(), an M3 formula, and its direct
#   training-only lmerMod fit. Returns invisible NULL.
test_tts_cv_singular_predictions <- function(split, formula, direct_fit) {
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 7L)
  predictions <- check_tts_cv_fit_table_keys(result, split$test, "M3", 7L)
  diagnostics <- result$diagnostics
  stopifnot(diagnostics$fixed_rank == 3L, isTRUE(diagnostics$singular), isTRUE(diagnostics$converged),
            diagnostics$status == "singular", diagnostics$optimizer_code == 0L,
            grepl("session", diagnostics$singular_groups, fixed = TRUE),
            diagnostics$gradient_check == "skipped", diagnostics$hessian_check == "skipped",
            grepl("singular", diagnostics$gradient_check_reason, ignore.case = TRUE),
            grepl("singular", diagnostics$hessian_check_reason, ignore.case = TRUE),
            all(predictions$status == "singular"), all(is.finite(predictions$predicted_tts)))
  test <- split$test
  test$side <- factor(as.character(test$side), levels = c("right", "left"))
  direct <- stats::predict(direct_fit, newdata = test, re.form = NULL, allow.new.levels = FALSE)
  stopifnot(isTRUE(all.equal(predictions$predicted_tts, unname(direct), tolerance = 1e-8)))
  invisible(NULL)
}

# Check the lme4 observation cutoff can skip checks despite a successful fit.
# Args: split fixture train/test tables, formula M3. Returns invisible NULL.
test_tts_cv_derivative_observation_limit <- function(split, formula) {
  train <- split$train[rep(seq_len(nrow(split$train)), length.out = 10000L), ]
  train$block_ix <- seq_len(nrow(train)) + max(split$test$block_ix)
  train$row_id <- paste(train$mouse, train$session, train$block_ix, sep = "::")
  result <- fit_tts_cv_fold(train, split$test, "M3", formula, 6L)
  predictions <- check_tts_cv_fit_table_keys(result, split$test, "M3", 6L)
  diagnostics <- result$diagnostics
  stopifnot(isTRUE(diagnostics$converged), identical(diagnostics$singular, FALSE),
            diagnostics$optimizer_code == 0L, all(is.finite(predictions$predicted_tts)),
            diagnostics$gradient_check == "skipped", diagnostics$hessian_check == "skipped",
            grepl("obs|row", diagnostics$gradient_check_reason, ignore.case = TRUE),
            grepl("obs|row", diagnostics$hessian_check_reason, ignore.case = TRUE))
  invisible(NULL)
}

# Check failures retain their test IDs and observed TTS without numeric predictions.
# Args: split named fixture train/test tables; formulas named R formula list.
# Returns invisible NULL. Unavailable residuals and errors are numeric NA.
test_tts_cv_fit_failure_statuses <- function(split, formulas) {
  aliased <- split$train
  aliased$nrew <- 2L
  for (model_id in c("M1", "M5")) {
    rank_failure <- fit_tts_cv_fold(aliased, split$test, model_id, formulas[[model_id]], 7L)
    predictions <- check_tts_cv_fit_table_keys(rank_failure, split$test, model_id, 7L)
    stopifnot(rank_failure$diagnostics$fixed_rank == 2L,
              rank_failure$diagnostics$status == "rank_deficient", all(predictions$status == "rank_deficient"),
              all(is.na(predictions$predicted_tts)), all(is.na(predictions$residual)),
              all(is.na(predictions$squared_error)))
  }

  single_session <- split$train$session[1L]
  train <- split$train[split$train$session == single_session, ]
  test <- split$test[split$test$session == single_session, ]
  fit_failure <- fit_tts_cv_fold(train, test, "M1", formulas$M1, 7L)
  predictions <- check_tts_cv_fit_table_keys(fit_failure, test, "M1", 7L)
  stopifnot(fit_failure$diagnostics$fixed_rank == 4L, fit_failure$diagnostics$status == "fit_error",
            all(predictions$status == "fit_error"), all(is.na(predictions$predicted_tts)),
            all(is.na(predictions$residual)), all(is.na(predictions$squared_error)))
  invisible(NULL)
}

# Exercise retry priority with controlled outcomes on a real fitted model.
# Args: fixture train/test tables, M3 formula and its successful lmerMod.
# Returns invisible NULL. Predictions remain in held-out row order and choices.
test_tts_cv_optimizer_retry <- function(split, formula, model) {
  original_fit <- fit_tts_mixed_candidate
  original_capture <- capture_tts_cv_conditions
  on.exit({
    assign("fit_tts_mixed_candidate", original_fit, envir = .GlobalEnv)
    assign("capture_tts_cv_conditions", original_capture, envir = .GlobalEnv)
  })

  retry_model <- model
  retry_model@optinfo$optimizer <- "bobyqa"
  retry_model@beta[1L] <- retry_model@beta[1L] + 2
  warned_model <- model
  warned_model@optinfo$conv$lme4 <- list(code = -1L, messages = "Fixture gradient warning.")
  warned_retry <- retry_model
  warned_retry@optinfo$conv$lme4 <- warned_model@optinfo$conv$lme4
  wrong_rows <- model
  rownames(wrong_rows@frame)[1L] <- "unexpected row ID"
  expected <- stats::predict(model, newdata = split$test, re.form = NULL, allow.new.levels = FALSE)
  fit_error <- list(model = NULL, messages = "Fixture optimizer error.", failure = "fit_error")
  original <- list(model = model, messages = character())
  warned <- list(model = warned_model, messages = character())
  retry <- list(model = retry_model, messages = character())
  retry_warned <- list(model = warned_retry, messages = character())
  calls <- character()
  attempts <- list()
  assign("fit_tts_mixed_candidate", function(formula, blocks, control = lme4::lmerControl()) {
    optimizer <- as.character(control$optimizer)
    calls <<- c(calls, optimizer)
    stopifnot(identical(rownames(blocks), split$train$row_id))
    if (optimizer == "bobyqa") stopifnot(control$optCtrl$maxfun == 100000)
    stopifnot(optimizer %in% names(attempts))
    attempts[[optimizer]]
  }, envir = .GlobalEnv)

  attempts <- list(nloptwrap = original)
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  stopifnot(identical(calls, "nloptwrap"),
            identical(result$diagnostics$selected_optimizer, "nloptwrap"),
            is.na(result$diagnostics$retry_optimizer))

  attempts <- list(nloptwrap = warned, bobyqa = retry)
  calls <- character()
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  predictions <- check_tts_cv_fit_table_keys(result, split$test, "M3", 2L)
  diagnostics <- result$diagnostics
  stopifnot(identical(calls, c("nloptwrap", "bobyqa")),
            identical(diagnostics$selected_optimizer, "bobyqa"), diagnostics$converged,
            diagnostics$first_optimizer == "nloptwrap", diagnostics$first_optimizer_code == 0L,
            grepl("Fixture gradient", diagnostics$first_message, fixed = TRUE),
            diagnostics$first_gradient_check == "ran", diagnostics$retry_hessian_check == "ran",
            isTRUE(all.equal(predictions$predicted_tts, unname(expected) + 2)))
  changed <- split$test
  changed$tts <- changed$tts + seq_len(nrow(changed))
  perturbed <- fit_tts_cv_fold(split$train, changed, "M3", formula, 2L)
  stopifnot(identical(perturbed$diagnostics$selected_optimizer, diagnostics$selected_optimizer),
            identical(perturbed$predictions$predicted_tts, predictions$predicted_tts))

  attempts <- list(nloptwrap = warned, bobyqa = retry_warned)
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  stopifnot(identical(result$diagnostics$selected_optimizer, "nloptwrap"), !result$diagnostics$converged,
            all(result$predictions$status == "warning"),
            isTRUE(all.equal(result$predictions$predicted_tts, unname(expected))))

  attempts <- list(nloptwrap = fit_error, bobyqa = retry_warned)
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  stopifnot(identical(result$diagnostics$selected_optimizer, "bobyqa"), !result$diagnostics$converged,
            all(result$predictions$status == "warning"),
            isTRUE(all.equal(result$predictions$predicted_tts, unname(expected) + 2)))

  # A chosen warned fit with some finite predictions keeps those rows and keys.
  attempts <- list(nloptwrap = warned, bobyqa = fit_error)
  assign("capture_tts_cv_conditions", function(expression) {
    call <- substitute(expression)
    scope <- parent.frame()
    captured <- original_capture(eval(call, scope))
    if (is.call(call) && identical(call[[1L]], quote(stats::predict))) captured$value[1L] <- Inf
    captured
  }, envir = .GlobalEnv)
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  predictions <- check_tts_cv_fit_table_keys(result, split$test, "M3", 2L)
  stopifnot(identical(result$diagnostics$selected_optimizer, "nloptwrap"),
            predictions$status[1L] == "prediction_error", is.na(predictions$squared_error[1L]),
            all(predictions$status[-1L] == "warning"), all(is.finite(predictions$squared_error[-1L])))
  assign("capture_tts_cv_conditions", original_capture, envir = .GlobalEnv)

  attempts <- list(nloptwrap = fit_error, bobyqa = fit_error)
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  predictions <- check_tts_cv_fit_table_keys(result, split$test, "M3", 2L)
  stopifnot(is.na(result$diagnostics$selected_optimizer), all(predictions$status == "fit_error"),
            all(is.na(predictions$squared_error)))

  calls <- character()
  attempts <- list(nloptwrap = list(model = wrong_rows, messages = character()))
  result <- fit_tts_cv_fold(split$train, split$test, "M3", formula, 2L)
  stopifnot(identical(calls, "nloptwrap"), all(result$predictions$status == "fit_error"))
  calls <- character()
  aliased <- transform(split$train, nrew = 2L)
  result <- fit_tts_cv_fold(aliased, split$test, "M3", formula, 2L)
  stopifnot(!length(calls), all(result$predictions$status == "rank_deficient"))

  attempts <- list(nloptwrap = warned)
  result <- fit_tts_cv_full(split$train, "M3", formula)
  stopifnot(identical(calls, "nloptwrap"), result$diagnostics$status == "convergence_warning",
            !nrow(result$predictions))
  invisible(NULL)
}

rcode_root <- get_tts_cv_fit_test_root()
source(file.path(rcode_root, "tts_cv.R"))
source(file.path(rcode_root, "tts_modeling.R"))
stopifnot(requireNamespace("lme4", quietly = TRUE))

# Run the direct fits before the feature gate so RED verifies the fixture too.
split <- make_tts_cv_fit_fixture()
direct_fits <- list(M1 = direct_tts_cv_fit(split$train, "M1"),
                    M3 = direct_tts_cv_fit(split$train, "M3"),
                    M4 = direct_tts_cv_fit(split$train, "M4"),
                    M5 = direct_tts_cv_fit(split$train, "M5"))
stopifnot(!lme4::isSingular(direct_fits$M4), direct_fits$M4@optinfo$conv$opt == 0L,
          is.null(direct_fits$M4@optinfo$derivs), !is.null(direct_fits$M3@optinfo$derivs))
singular_split <- make_tts_cv_singular_fixture(split)
direct_singular_fit <- direct_tts_cv_fit(singular_split$train, "M3")
stopifnot(lme4::isSingular(direct_singular_fit), direct_singular_fit@optinfo$conv$opt == 0L)

required_functions <- c("tts_cv_candidate_formulas", "fit_tts_cv_fold")
missing_functions <- required_functions[!vapply(required_functions, exists, logical(1), mode = "function")]
if (length(missing_functions)) {
  stop("Missing TTS CV fit functions: ", paste(missing_functions, collapse = ", "), call. = FALSE)
}

formulas <- test_tts_cv_candidate_formulas()
test_tts_cv_direct_predictions(split, formulas, direct_fits)
test_tts_cv_no_test_outcome_leakage(split, formulas)
test_tts_cv_singular_predictions(singular_split, formulas$M3, direct_singular_fit)
test_tts_cv_derivative_observation_limit(split, formulas$M3)
test_tts_cv_fit_failure_statuses(split, formulas)
test_tts_cv_optimizer_retry(split, formulas$M3, direct_fits$M3)
cat("All TTS CV fit tests passed.\n")
