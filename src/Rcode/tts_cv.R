# In-memory fold assignment and regression for prediction within known TTS sessions.

for (.tts_cv_source_frame in rev(sys.frames())) {
  if (!is.null(.tts_cv_source_frame$ofile)) {
    .tts_cv_source_directory <- dirname(normalizePath(.tts_cv_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.tts_cv_source_directory, "tts_modeling.R"), local = TRUE)
rm(.tts_cv_source_frame, .tts_cv_source_directory)

# Assign each eligible block to a balanced test fold within its own session.
#
# Args:
#   blocks: data.frame(n_blocks, p) of prepared eligible rows with character
#     mouse/session/row_id, numeric original session-local block_ix, nonnegative
#     numeric tts (choices) and nrew (previous rewarded trials), and side
#     (right or left, character or factor). Row and block identities are unique.
#   sessions: data.frame(n_sessions, p) with character mouse/session. Session
#     IDs are globally unique and the roster includes sessions with zero blocks.
#   requested_k: positive integer-valued scalar (number of test folds).
#   seed: nonnegative integer-valued scalar for this assignment's RNG scope.
#
# Returns:
#   Named list with integer requested_k, integer used_k, logical feasible,
#   manifest (row_id, mouse, session, block_ix, integer fold), support (mouse,
#   session, n_eligible, logical limiting), and training_support (fold, mouse,
#   session, side, n_blocks, n_distinct_nrew). A session is limiting if its count
#   equals the minimum and forces a reduction. If used_k < 2, the manifest and
#   training_support have zero rows. Fold and support counts are unitless.
assign_tts_cv_folds <- function(blocks, sessions, requested_k, seed) {
  if (!is.numeric(requested_k) || length(requested_k) != 1L || !is.finite(requested_k) ||
      requested_k < 1 || requested_k > .Machine$integer.max || requested_k != floor(requested_k)) {
    stop("requested_k must be a positive integer scalar.", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) ||
      seed < 0 || seed > .Machine$integer.max || seed != floor(seed)) {
    stop("seed must be a nonnegative integer scalar.", call. = FALSE)
  }
  validate_tts_cv_roster(sessions)
  validate_tts_cv_block_keys(blocks, sessions, "blocks")
  validate_tts_cv_model_inputs(blocks)

  support <- sessions[order(sessions$session, method = "radix"), c("mouse", "session"), drop = FALSE]
  rownames(support) <- NULL
  support$n_eligible <- tabulate(match(blocks$session, support$session), nbins = nrow(support))
  requested_k <- as.integer(requested_k)
  used_k <- if (nrow(support)) min(requested_k, min(support$n_eligible)) else 0L
  support$limiting <- support$n_eligible == used_k & used_k < requested_k
  feasible <- used_k >= 2L

  # Sort by the original numeric indices so CSV row order cannot change the map.
  block_order <- if (feasible) order(blocks$session, blocks$block_ix, method = "radix") else integer()
  blocks <- blocks[block_order, , drop = FALSE]
  fold_count <- if (feasible) used_k else 0L
  folds <- if (feasible) draw_tts_cv_folds(support$n_eligible, fold_count, seed) else integer()
  manifest <- blocks[, c("row_id", "mouse", "session", "block_ix"), drop = FALSE]
  rownames(manifest) <- NULL
  manifest$fold <- folds
  training_support <- summarize_tts_cv_training_support(blocks, folds, support, fold_count)
  list(manifest = manifest, requested_k = requested_k, used_k = used_k,
       feasible = feasible, support = support, training_support = training_support)
}

# Return the exact seven fixed/random candidate formulas for known-session CV.
# Input: none. Returns a named list of seven R formulas (M1-M7). TTS is in
# choices, nrew is in previous rewarded trials, and side has right as reference.
tts_cv_candidate_formulas <- function() {
  formula_text <- c(tts_population_formula_text(),
                    M5 = "tts ~ nrew * side",
                    M6 = "tts ~ nrew + side + (1 | mouse) + (nrew * side | mouse:session)",
                    M7 = "tts ~ nrew + side + (nrew + side | mouse) + (nrew * side | mouse:session)")
  lapply(formula_text, stats::as.formula, env = baseenv())
}

# Fit one training split and predict its held-out blocks with learned group effects.
#
# Args:
#   train, test: nonempty data.frames(n_blocks, p), each one row per original
#     eligible block (character row_id/mouse/session, numeric local block_ix),
#     tts (choices), nrew (previous rewarded trials) and right/left side. Block
#     identities are disjoint across the two tables. Test outcomes are only scored.
#   model_id: character(1), M1-M7. formula: R formula used for this model.
#   fold: positive integer-valued scalar identifying the held-out fold.
#
# Returns:
#   list(predictions, diagnostics, variance_components). Predictions has one row
#   per test block with its original keys, observed/predicted TTS and residual
#   (choices), squared error (choices squared) and status. Fit or prediction
#   failures retain block keys and missing estimates. Diagnostics has one row
#   for the model/fold, and variance_components uses the lme4 VarCorr units.
fit_tts_cv_fold <- function(train, test, model_id, formula, fold) {
  if (!is.data.frame(test) || nrow(test) == 0L) stop("test must contain held-out blocks.", call. = FALSE)
  if (!is.numeric(fold) || length(fold) != 1L || !is.finite(fold) ||
      fold < 1 || fold > .Machine$integer.max || fold != floor(fold)) {
    stop("fold must be a positive integer scalar.", call. = FALSE)
  }
  fit_tts_cv_model(train, test, model_id, formula, fold = as.integer(fold))
}

# Refit one formula on all eligible blocks for diagnostics without predictions.
# Args: blocks data.frame(n_blocks, p), model_id character(1) and R formula as
#   in fit_tts_cv_fold(). TTS is choices, nrew previous rewarded trials.
# Returns: the same list as fit_tts_cv_fold(), with zero predictions and
#   diagnostics/variance_components tagged fit_scope="full_data", fold=NA.
fit_tts_cv_full <- function(blocks, model_id, formula) {
  if (!is.data.frame(blocks)) stop("blocks must be a data.frame.", call. = FALSE)
  fit_tts_cv_model(blocks, blocks[FALSE, , drop = FALSE], model_id, formula, fold = NA_integer_)
}

# Fit and diagnose a candidate on eligible training data and optionally predict.
# Args: train/test block data.frames, model_id character(1), and R formula as in
#   fit_tts_cv_fold(). An empty test and integer NA fold request a full-data refit.
# Returns: the prediction, diagnostic and variance tables of fit_tts_cv_fold().
fit_tts_cv_model <- function(train, test, model_id, formula, fold) {
  if (!is.character(model_id) || length(model_id) != 1L || !model_id %in% paste0("M", 1:7) ||
      !inherits(formula, "formula") || length(formula) != 3L) {
    stop("A candidate requires an M1-M7 model_id and two-sided R formula.", call. = FALSE)
  }
  key_columns <- c("row_id", "mouse", "session", "block_ix")
  validate_tts_cv_columns(train, key_columns, "training blocks")
  validate_tts_cv_columns(test, key_columns, "test blocks")
  input_keys <- rbind(train[, key_columns], test[, key_columns])
  owners <- unique(input_keys[, c("mouse", "session")])
  validate_tts_cv_roster(owners)
  validate_tts_cv_block_keys(input_keys, owners, "train and test blocks")
  validate_tts_cv_model_inputs(train)
  validate_tts_cv_model_inputs(test)
  if (!nrow(train)) stop("train must contain eligible blocks.", call. = FALSE)

  side_levels <- c("right", "left")
  train$side <- factor(train$side, levels = side_levels)
  test$side <- factor(test$side, levels = side_levels)
  rownames(train) <- train$row_id
  rownames(test) <- test$row_id
  mixed <- model_id != "M5"
  fit_scope <- if (is.na(fold)) "full_data" else "fold"
  result <- new_tts_cv_fit_result(train, test, model_id, formula, fold, fit_scope, mixed)

  design <- capture_tts_cv_conditions(tts_cv_fixed_design_rank(train, formula, mixed))
  if (inherits(design$value, "error")) {
    return(mark_tts_cv_fit_unavailable(result, "fit_error", c(design$messages, conditionMessage(design$value))))
  }
  result$diagnostics$fixed_rank <- design$value$rank
  result$diagnostics$fixed_columns <- design$value$columns
  if (result$diagnostics$fixed_rank < result$diagnostics$fixed_columns) {
    return(mark_tts_cv_fit_unavailable(result, "rank_deficient", c(design$messages,
                                                                  "Training fixed-effect design is rank deficient.")))
  }

  if (mixed) {
    fitted <- fit_tts_mixed_candidate(formula, train)
    model <- fitted$model
    messages <- c(design$messages, fitted$messages)
  } else {
    fitted <- capture_tts_cv_conditions(stats::lm(formula, data = train, contrasts = design$value$contrasts,
                                                  na.action = stats::na.fail))
    model <- fitted$value
    messages <- c(design$messages, fitted$messages)
    if (inherits(model, "error")) {
      messages <- c(messages, conditionMessage(model))
      model <- NULL
    }
  }
  if (is.null(model)) return(mark_tts_cv_fit_unavailable(result, "fit_error", messages))
  if (!identical(rownames(stats::model.frame(model)), train$row_id)) {
    return(mark_tts_cv_fit_unavailable(result, "fit_error", c(messages, "Fit changed the training row IDs.")))
  }

  result$diagnostics$n_parameters <- as.integer(attr(stats::logLik(model), "df"))
  result$diagnostics$residual_scale <- stats::sigma(model)
  result$diagnostics$converged <- TRUE
  if (mixed) {
    result <- add_tts_cv_mixed_diagnostics(result, model)
    messages <- c(messages, result$diagnostics$convergence_message)
    if (!result$diagnostics$converged) {
      return(mark_tts_cv_fit_unavailable(result, "convergence_warning", messages))
    }
  }
  messages <- unique(messages[nzchar(messages)])
  fit_status <- if (isTRUE(result$diagnostics$singular)) "singular" else if (length(messages)) "warning" else "ok"
  result$diagnostics$status <- fit_status
  result$diagnostics$message <- paste(messages, collapse = "; ")
  if (!nrow(test)) return(result)

  predicted <- if (mixed) {
    capture_tts_cv_conditions(stats::predict(model, newdata = test, re.form = NULL, allow.new.levels = FALSE))
  } else {
    capture_tts_cv_conditions(stats::predict(model, newdata = test))
  }
  messages <- c(messages, predicted$messages)
  if (inherits(predicted$value, "error")) {
    return(mark_tts_cv_fit_unavailable(result, "prediction_error", c(messages, conditionMessage(predicted$value))))
  }
  if (!is.numeric(predicted$value) || length(predicted$value) != nrow(test) ||
      (!is.null(names(predicted$value)) && !identical(names(predicted$value), test$row_id))) {
    return(mark_tts_cv_fit_unavailable(result, "prediction_error", c(messages, "Prediction changed the test row IDs.")))
  }

  estimate <- as.numeric(predicted$value)
  residual <- test$tts - estimate
  squared_error <- residual^2
  valid <- is.finite(estimate) & is.finite(residual) & is.finite(squared_error)
  if (fit_status == "ok" && length(predicted$messages)) fit_status <- "warning"
  result$predictions$predicted_tts[valid] <- estimate[valid]
  result$predictions$residual[valid] <- residual[valid]
  result$predictions$squared_error[valid] <- squared_error[valid]
  result$predictions$status <- ifelse(valid, fit_status, "prediction_error")
  result$diagnostics$status <- if (all(valid)) fit_status else "prediction_error"
  if (any(!valid)) messages <- c(messages, "Nonfinite prediction or error for one or more test blocks.")
  result$diagnostics$message <- paste(unique(messages), collapse = "; ")
  result
}

# Evaluate fixed-effect rank separately from grouping/covariance support.
# Args: train data.frame(n_train, p) with TTS in choices, nrew in previous
#   rewarded trials, and side already factored right then left. formula is the
#   candidate R formula and mixed logical(1) indicates random terms to strip.
# Returns: list(rank, columns, contrasts). rank/columns are integer counts of
#   estimated and available fixed-design directions, contrasts codes side.
tts_cv_fixed_design_rank <- function(train, formula, mixed) {
  fixed_formula <- if (mixed) lme4::nobars(formula) else formula
  contrasts <- if ("side" %in% all.vars(fixed_formula[[3L]])) {
    list(side = stats::contr.treatment(c("right", "left")))
  } else NULL
  frame <- stats::model.frame(fixed_formula, data = train, na.action = stats::na.fail)
  design <- stats::model.matrix(fixed_formula, data = frame, contrasts.arg = contrasts)
  list(rank = qr(design)$rank, columns = ncol(design), contrasts = contrasts)
}

# Create correctly keyed empty fit results before numerical work can fail.
# Args: eligible train/test block data.frames as in fit_tts_cv_fold(), model_id
#   and fit_scope character scalars, formula R formula, fold integer scalar
#   (NA for a refit), mixed logical scalar. Returns the three fit result tables.
new_tts_cv_fit_result <- function(train, test, model_id, formula, fold, fit_scope, mixed) {
  predictions <- test[, c("row_id", "mouse", "session", "block_ix", "nrew", "side"), drop = FALSE]
  rownames(predictions) <- NULL
  predictions$fold <- rep(fold, nrow(test))
  predictions$model_id <- rep(model_id, nrow(test))
  predictions$observed_tts <- test$tts
  predictions$predicted_tts <- rep(NA_real_, nrow(test))
  predictions$residual <- rep(NA_real_, nrow(test))
  predictions$squared_error <- rep(NA_real_, nrow(test))
  predictions$status <- rep("fit_error", nrow(test))

  derivative_status <- if (mixed) "unknown" else "inapplicable"
  derivative_reason <- if (mixed) "No fitted mixed model." else "Ordinary linear regression."
  diagnostics <- data.frame(
    model_id = model_id, fold = fold, fit_scope = fit_scope, formula = paste(deparse(formula), collapse = " "),
    n_train = nrow(train), n_test = nrow(test), n_mice = length(unique(train$mouse)),
    n_sessions = length(unique(train$session)), fixed_rank = NA_integer_, fixed_columns = NA_integer_,
    optimizer_code = NA_integer_, optimizer_message = "", convergence_message = "", converged = FALSE,
    singular = NA, singular_groups = NA_character_, gradient_check = derivative_status,
    gradient_check_reason = derivative_reason, hessian_check = derivative_status,
    hessian_check_reason = derivative_reason, n_parameters = NA_integer_, residual_scale = NA_real_,
    status = "fit_error", message = "", stringsAsFactors = FALSE
  )
  variance_components <- data.frame(grp = character(), var1 = character(), var2 = character(),
                                    vcov = numeric(), sdcor = numeric(), model_id = character(),
                                    fold = integer(), fit_scope = character())
  list(predictions = predictions, diagnostics = diagnostics, variance_components = variance_components)
}

# Capture warnings, messages and errors from a regression-related R expression.
# Args: expression to evaluate in its calling environment. The expression's
#   result type and physical units are preserved.
# Returns: list(value, messages), with an error object as value on failure.
capture_tts_cv_conditions <- function(expression) {
  messages <- character()
  value <- tryCatch(
    withCallingHandlers(
      expression,
      warning = function(condition) {
        messages <<- c(messages, conditionMessage(condition))
        invokeRestart("muffleWarning")
      },
      message = function(condition) {
        messages <<- c(messages, conditionMessage(condition))
        invokeRestart("muffleMessage")
      }
    ), error = identity
  )
  list(value = value, messages = unique(messages))
}

# Label all expected prediction rows unavailable without dropping observed TTS.
# Args: result named list from new_tts_cv_fit_result(), status character(1),
#   messages character vector. Returns updated result with trial units unchanged.
mark_tts_cv_fit_unavailable <- function(result, status, messages) {
  result$diagnostics$status <- status
  result$diagnostics$message <- paste(unique(messages[nzchar(messages)]), collapse = "; ")
  result$predictions$status[] <- status
  result
}

# Export mixed-model optimization, singularity and variance component evidence.
# Args: result fit tables with one model/fold diagnostic row, model fitted lmerMod.
# Returns: updated fit tables. VarCorr units follow the associated random terms.
add_tts_cv_mixed_diagnostics <- function(result, model) {
  diagnostics <- result$diagnostics
  optimizer <- model@optinfo
  optimizer_code <- optimizer$conv$opt
  if (length(optimizer_code) == 1L) diagnostics$optimizer_code <- as.integer(optimizer_code)
  diagnostics$optimizer_message <- paste(optimizer$message, collapse = "; ")
  check_messages <- optimizer$conv$lme4$messages
  diagnostics$convergence_message <- paste(check_messages, collapse = "; ")
  boundary_messages <- startsWith(as.character(check_messages), "boundary (singular) fit")
  diagnostics$converged <- isTRUE(diagnostics$optimizer_code == 0L) &&
    isTRUE(all(boundary_messages)) && isTRUE(all(optimizer$conv$lme4$code == 0L))

  controls <- lme4::lmerControl()$checkConv
  singular_tolerance <- controls$check.conv.singular$tol
  diagnostics$singular <- lme4::isSingular(model, tol = singular_tolerance)
  diagnostics$singular_groups <- ""
  if (diagnostics$singular) {
    pca <- lme4::rePCA(model)
    affected <- names(pca)[vapply(pca, function(group) any(group$sdev < singular_tolerance), logical(1))]
    diagnostics$singular_groups <- if (length(affected)) paste(affected, collapse = "; ") else NA_character_
  }
  derivative <- tts_cv_derivative_check(model, diagnostics$singular, controls)
  diagnostics$gradient_check <- derivative$status
  diagnostics$gradient_check_reason <- derivative$reason
  diagnostics$hessian_check <- derivative$status
  diagnostics$hessian_check_reason <- derivative$reason
  result$diagnostics <- diagnostics

  variance <- as.data.frame(lme4::VarCorr(model))
  variance$model_id <- diagnostics$model_id
  variance$fold <- diagnostics$fold
  variance$fit_scope <- diagnostics$fit_scope
  result$variance_components <- variance
  result
}

# Interpret the derivative checks of the installed, inspected lme4 fit path.
# Args: model lmerMod, singular logical(1) from its isSingular check, controls
#   named checkConv list from the default lmerControl used by the mixed fitter.
# Returns: list(status, reason), two character scalars for gradient and Hessian
#   checks. NA derivatives or unverified lme4 versions are reported conservatively.
tts_cv_derivative_check <- function(model, singular, controls) {
  version <- as.character(utils::packageVersion("lme4"))
  if (version != "1.1.38") {
    return(list(status = "unknown", reason = paste("Derivative-check flow unverified for lme4", version)))
  }
  if (singular) return(list(status = "skipped", reason = "lme4 returned early for a singular fit."))

  reasons <- character()
  if (stats::nobs(model) >= controls$check.conv.nobsmax) {
    reasons <- c(reasons, sprintf("training observations reached the lme4 limit (%d)", controls$check.conv.nobsmax))
  }
  if (length(lme4::getME(model, "theta")) >= controls$check.conv.nparmax) {
    reasons <- c(reasons, sprintf("covariance parameters reached the lme4 limit (%d)", controls$check.conv.nparmax))
  }
  if (length(reasons)) return(list(status = "skipped", reason = paste(reasons, collapse = "; ")))

  derivatives <- model@optinfo$derivs
  if (is.null(derivatives)) return(list(status = "unknown", reason = "Fit has no derivative evidence."))
  if (anyNA(derivatives$gradient)) {
    return(list(status = "skipped", reason = "lme4 returned early because the gradient contains NA."))
  }
  if (!length(derivatives$gradient) || is.null(derivatives$Hessian)) {
    return(list(status = "unknown", reason = "Fit has incomplete derivative evidence."))
  }
  list(status = "ran", reason = "Derivatives were available and lme4 reached both checks.")
}

# Check the owned roster before using it to validate block rows or count support.
# Args: sessions data.frame(n_sessions, p) with character mouse/session IDs.
# Returns: invisible NULL or an error. IDs have no physical units.
validate_tts_cv_roster <- function(sessions) {
  validate_tts_cv_columns(sessions, c("mouse", "session"), "session roster")
  validate_tts_cv_ids(sessions$mouse, "session roster mouse")
  validate_tts_cv_ids(sessions$session, "session roster session")
  if (anyDuplicated(sessions$session)) {
    stop("Each session must have a unique row and owner in the session roster.", call. = FALSE)
  }
  invisible(NULL)
}

# Check one block per original mouse/session/index and the declared session owner.
# Args: rows data.frame(n_blocks, p) with character mouse/session/row_id and
#   numeric original block_ix. sessions is a validated session roster data.frame.
#   label is a character scalar describing the source table. Indices are unitless.
# Returns: invisible NULL or an error.
validate_tts_cv_block_keys <- function(rows, sessions, label) {
  key_columns <- c("mouse", "session", "block_ix")
  validate_tts_cv_columns(rows, c(key_columns, "row_id"), label)
  validate_tts_cv_ids(rows$mouse, paste(label, "mouse"))
  validate_tts_cv_ids(rows$session, paste(label, "session"))
  validate_tts_cv_ids(rows$row_id, paste(label, "row_id"))
  block_ix <- rows$block_ix
  if (!is.numeric(block_ix) || any(!is.finite(block_ix) | block_ix < 0 | block_ix != floor(block_ix))) {
    stop(label, " contains an invalid original block_ix.", call. = FALSE)
  }
  if (anyDuplicated(rows$row_id) || anyDuplicated(rows[, key_columns, drop = FALSE])) {
    stop(label, " contains duplicate row_id or original block keys.", call. = FALSE)
  }
  roster_row <- match(rows$session, sessions$session)
  if (anyNA(roster_row) || any(rows$mouse != sessions$mouse[roster_row])) {
    stop(label, " session IDs and mouse owners must agree with the session roster.", call. = FALSE)
  }
  invisible(NULL)
}

# Check that frozen modeling inputs are eligible without filtering or recoding.
# Args: blocks data.frame(n_blocks, p) with tts (choices), nrew (previous rewarded
#   trials) and right/left side (character or factor).
# Returns: invisible NULL or an error for missing or invalid values.
validate_tts_cv_model_inputs <- function(blocks) {
  validate_tts_cv_columns(blocks, c("tts", "nrew", "side"), "blocks")
  if (!is.numeric(blocks$tts) || any(!is.finite(blocks$tts) | blocks$tts < 0) ||
      !is.numeric(blocks$nrew) || any(!is.finite(blocks$nrew) | blocks$nrew < 0)) {
    stop("blocks must have finite, nonnegative tts and nrew values.", call. = FALSE)
  }
  if (!all(blocks$side %in% c("right", "left"))) {
    stop("blocks must have a right or left side on every row.", call. = FALSE)
  }
  invisible(NULL)
}

# Check a table schema. Args: rows data.frame(n_rows, p), required character
#   vector of column names, and label character scalar. No physical units.
# Returns: invisible NULL or an error listing missing required columns.
validate_tts_cv_columns <- function(rows, required, label) {
  if (!is.data.frame(rows)) stop(label, " must be a data.frame.", call. = FALSE)
  missing_columns <- setdiff(required, names(rows))
  if (length(missing_columns)) {
    stop(label, " is missing required columns: ", paste(missing_columns, collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Check an identity column. Args: ids character(n_rows), label character(1).
# Returns: invisible NULL or an error for a missing or blank ID. No units.
validate_tts_cv_ids <- function(ids, label) {
  if (!is.character(ids) || anyNA(ids) || any(!nzchar(trimws(ids)))) {
    stop(label, " IDs must be nonmissing, nonblank character values.", call. = FALSE)
  }
  invisible(NULL)
}

# Draw balanced fold labels without changing the caller's random sequence.
# Args: session_counts integer(n_sessions) of eligible rows in sorted session
#   order, used_k integer(1) >= 2 and <= every session count, seed integer-valued
#   scalar. All counts are unitless. Returns integer(sum(session_counts)).
draw_tts_cv_folds <- function(session_counts, used_k, seed) {
  had_rng <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_rng) previous_rng <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_rng) assign(".Random.seed", previous_rng, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  })
  set.seed(seed)
  folds <- integer(sum(session_counts))
  offsets <- c(0L, cumsum(session_counts))
  for (index in seq_along(session_counts)) {
    rows <- seq.int(offsets[index] + 1L, offsets[index + 1L])
    # Choose which folds get the extra rows before shuffling blocks between folds.
    labels <- rep(sample.int(used_k), length.out = length(rows))
    folds[rows] <- labels[sample.int(length(rows))]
  }
  folds
}

# Count training blocks and distinct previous reward counts by fold/session/side.
# Args: blocks data.frame(n_blocks, p) with session, side and nrew (rewarded
#   trials), folds integer(n_blocks) of test labels aligned to blocks, sessions
#   data.frame(n_sessions, p) with character mouse/session, and fold_count
#   integer(1). For an infeasible assignment, all block and fold inputs are empty.
# Returns: data.frame(fold_count * n_sessions * 2, 6), with both sides even when
#   absent. n_blocks and n_distinct_nrew are unitless counts of training support.
summarize_tts_cv_training_support <- function(blocks, folds, sessions, fold_count) {
  sides <- c("right", "left")
  support <- expand.grid(side = sides, session = sessions$session, fold = seq_len(fold_count),
                         KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  support$mouse <- sessions$mouse[match(support$session, sessions$session)]
  support$n_blocks <- integer(nrow(support))
  support$n_distinct_nrew <- integer(nrow(support))
  for (fold in seq_len(fold_count)) {
    in_train <- folds != fold
    training <- data.frame(side = factor(blocks$side[in_train], levels = sides),
                           session = factor(blocks$session[in_train], levels = sessions$session),
                           nrew = blocks$nrew[in_train])
    distinct <- unique(training)
    # table() uses the same side-within-session ordering as the support grid.
    fold_rows <- support$fold == fold
    support$n_blocks[fold_rows] <- as.integer(table(training$side, training$session))
    support$n_distinct_nrew[fold_rows] <- as.integer(table(distinct$side, distinct$session))
  }
  support[, c("fold", "mouse", "session", "side", "n_blocks", "n_distinct_nrew"), drop = FALSE]
}
