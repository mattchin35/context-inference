# Fold assignment, regression and scoring for prediction within known TTS sessions.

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

# Score all seven candidates on the shared manifest and compare six paired models.
#
# Args:
#   predictions: data.frame(n_blocks * 7, p) from fit_tts_cv_fold(), including
#     exactly one row per expected block/model, with missing numeric values on
#     failure. TTS and residuals are in choices, squared errors in choices^2.
#   manifest: data.frame(n_blocks, 5) with unique character row_id, mouse and
#     session, numeric original session-local block_ix and positive integer fold.
#   comparisons: NULL for the original six pairs, or a data.frame with unique
#     reference/candidate model ID pairs to score instead. IDs have no units.
#
# Returns:
#   list(session_scores, mouse_scores, model_scores, contrasts). Session and
#   mouse MSEs and contrast MSE improvements are in choices^2. Cohort RMSEs and
#   contrast RMSE improvements are in choices. Coverage includes n_expected,
#   n_scored, status and affected fold IDs for each scope. Primary scores require
#   complete coverage. The model scores also include RMSEs on the intersection
#   of scored blocks across models with any valid scores. Secondary contrasts
#   use each pair's common blocks. Both use only represented sessions and mice.
score_tts_cv <- function(predictions, manifest, comparisons = NULL) {
  model_ids <- names(tts_cv_candidate_formulas())
  if (is.null(comparisons)) {
    comparisons <- data.frame(reference = c("M5", "M2", "M3", "M2", "M6", "M7"),
                              candidate = c("M1", "M1", "M2", "M6", "M7", "M4"))
  }
  validate_tts_cv_columns(comparisons, c("reference", "candidate"), "comparisons")
  if (!nrow(comparisons) || !all(c(comparisons$reference, comparisons$candidate) %in% model_ids) ||
      any(comparisons$reference == comparisons$candidate) ||
      anyDuplicated(comparisons[c("reference", "candidate")])) {
    stop("Provide unique pairs of distinct candidate model IDs.", call. = FALSE)
  }
  errors <- align_tts_cv_squared_errors(predictions, manifest, model_ids)
  groups <- make_tts_cv_score_groups(manifest)
  participates <- colSums(!is.na(errors)) > 0L
  common <- any(participates) & (rowSums(!is.na(errors[, participates, drop = FALSE])) == sum(participates))
  n_common <- sum(common)
  summaries <- stats::setNames(vector("list", length(model_ids)), model_ids)
  session_scores <- mouse_scores <- model_scores <- summaries
  for (model_id in model_ids) {
    summary <- summarize_tts_cv_errors(errors[, model_id], manifest$fold, groups)
    summaries[[model_id]] <- summary
    complete <- tts_cv_complete_coverage(summary$n_expected, summary$n_scored)
    summary$mse[!complete] <- NA_real_
    summary$status <- ifelse(complete, "complete", "incomplete")
    summary$model_id <- model_id
    columns <- c("model_id", "mouse", "session", "mse", "n_expected", "n_scored", "status", "affected_folds")
    session_scores[[model_id]] <- summary[summary$scope == "session", columns, drop = FALSE]
    mouse_scores[[model_id]] <- summary[summary$scope == "mouse", setdiff(columns, "session"), drop = FALSE]
    cohort <- summary[summary$scope == "cohort", , drop = FALSE]
    common_mse <- rep(NA_real_, 3L)
    if (participates[[model_id]] && n_common > 0L) {
      if (all(common)) {
        common_mse <- cohort$mse
      } else {
        common_error <- errors[, model_id]
        common_error[!common] <- NA_real_
        common_summary <- summarize_tts_cv_errors(common_error, manifest$fold, groups)
        common_mse <- common_summary$mse[common_summary$scope == "cohort"]
      }
    }
    model_scores[[model_id]] <- data.frame(
      model_id = model_id,
      rmse_equal_session = sqrt(cohort$mse[cohort$weighting == "equal_session"]),
      rmse_pooled_blocks = sqrt(cohort$mse[cohort$weighting == "pooled_blocks"]),
      rmse_equal_mouse = sqrt(cohort$mse[cohort$weighting == "equal_mouse"]),
      n_expected = cohort$n_expected[1L], n_scored = cohort$n_scored[1L],
      status = cohort$status[1L], affected_folds = cohort$affected_folds[1L],
      n_common = if (participates[[model_id]]) n_common else 0L,
      rmse_common_equal_session = sqrt(common_mse[1L]),
      rmse_common_pooled_blocks = sqrt(common_mse[2L]),
      rmse_common_equal_mouse = sqrt(common_mse[3L])
    )
  }

  contrasts <- vector("list", nrow(comparisons))
  for (index in seq_len(nrow(comparisons))) {
    reference <- comparisons$reference[index]
    candidate <- comparisons$candidate[index]
    reference_error <- errors[, reference]
    candidate_error <- errors[, candidate]
    matched <- !is.na(reference_error) & !is.na(candidate_error)
    if (all(matched)) {
      contrasts[[index]] <- summarize_tts_cv_contrast(summaries[[reference]], summaries[[candidate]],
                                                       reference, candidate, "primary")
      next
    }

    # Apply the same row mask to both errors before forming any weighted mean.
    reference_error[!matched] <- NA_real_
    candidate_error[!matched] <- NA_real_
    reference_summary <- summarize_tts_cv_errors(reference_error, manifest$fold, groups)
    candidate_summary <- summarize_tts_cv_errors(candidate_error, manifest$fold, groups)
    contrasts[[index]] <- rbind(
      summarize_tts_cv_contrast(reference_summary, candidate_summary, reference, candidate, "primary"),
      summarize_tts_cv_contrast(reference_summary, candidate_summary, reference, candidate, "secondary")
    )
  }

  list(session_scores = do.call(rbind, unname(session_scores)),
       mouse_scores = do.call(rbind, unname(mouse_scores)),
       model_scores = do.call(rbind, unname(model_scores)),
       contrasts = do.call(rbind, contrasts))
}

# Describe relevant prediction-fold outcomes in model-score row order.
# Args: diagnostic and score data.frames, with one row per model/fold and one
#   per model respectively. NULL or older diagnostics can omit retry evidence.
# Returns a character vector of fold notes, one per model, with empty entries
#   for models without any documented issue or successful retry.
tts_cv_fold_notes <- function(diagnostics, model_scores) {
  notes <- character(nrow(model_scores))
  if (is.null(diagnostics)) return(notes)
  folds <- diagnostics[diagnostics$fit_scope %in% "fold", , drop = FALSE]
  modern <- all(c("fold", "converged", "selected_optimizer", "retry_optimizer", "n_scored") %in% names(folds))
  for (i in seq_len(nrow(model_scores))) {
    model <- model_scores$model_id[i]
    rows <- folds[folds$model_id %in% model, , drop = FALSE]
    if (modern) {
      recovered <- rows$converged %in% TRUE & nzchar(rows$retry_optimizer, keepNA = TRUE) &
        rows$selected_optimizer == rows$retry_optimizer
      warned <- rows$converged %in% FALSE & rows$n_scored > 0L
      missing <- rows$n_scored %in% 0L
      details <- c(tts_cv_fold_note(rows$fold[which(recovered)], "converged on retry"),
                   tts_cv_fold_note(rows$fold[which(warned)], "retained predictions with a convergence warning"),
                   tts_cv_fold_note(rows$fold[missing], "no usable predictions"))
    } else {
      warned <- rows$status %in% "convergence_warning"
      details <- if (any(warned)) {
        message <- sprintf("%d of %d %s fold fits missed the convergence criterion", sum(warned), nrow(rows), model)
        if ("fold" %in% names(rows)) {
          message <- paste0(message, " (folds ", paste(sort(rows$fold[warned]), collapse = ", "), ")")
        }
        message
      }
    }
    if (length(details)) notes[i] <- paste0(paste(details, collapse = "; "), ".")
  }
  notes
}

# Args: integer fold IDs and a character description. Returns a note or NULL.
tts_cv_fold_note <- function(folds, description) {
  if (length(folds)) {
    sprintf("%s in %s %s", description, if (length(folds) == 1L) "fold" else "folds",
            paste(sort(folds), collapse = ", "))
  }
}

# Args: saved model-score data.frame. Returns the common block count or
#   integer NA when all models are complete or the saved run lacks the score.
tts_cv_common_block_count <- function(model_scores) {
  if (any(model_scores$n_scored < model_scores$n_expected) && any(is.finite(model_scores$n_common))) {
    return(max(model_scores$n_common, na.rm = TRUE))
  }
  NA_integer_
}

# Validate the full block/model grid and align valid scores by explicit keys.
# Args: predictions/manifest as in score_tts_cv(), model_ids character(n_models).
# Returns: numeric matrix(n_blocks, n_models) in manifest-row/model column order,
# with squared errors in choices^2 and NA for any unavailable score.
align_tts_cv_squared_errors <- function(predictions, manifest, model_ids) {
  key_columns <- c("row_id", "mouse", "session", "block_ix", "fold")
  numeric_columns <- c("observed_tts", "predicted_tts", "residual", "squared_error")
  validate_tts_cv_columns(manifest, key_columns, "fold manifest")
  validate_tts_cv_columns(predictions, c(key_columns, "model_id", "status", numeric_columns), "predictions")
  owners <- unique(manifest[, c("mouse", "session"), drop = FALSE])
  validate_tts_cv_roster(owners)
  validate_tts_cv_block_keys(manifest, owners, "fold manifest")
  if (!is.numeric(manifest$fold) || any(!is.finite(manifest$fold) | manifest$fold < 1 |
                                         manifest$fold != floor(manifest$fold))) {
    stop("The manifest must contain positive integer fold values.", call. = FALSE)
  }

  validate_tts_cv_ids(predictions$row_id, "prediction row_id")
  validate_tts_cv_ids(predictions$model_id, "prediction model_id")
  block_position <- match(predictions$row_id, manifest$row_id)
  model_position <- match(predictions$model_id, model_ids)
  if (anyNA(block_position) || anyNA(model_position)) {
    stop("Predictions contain an unknown block or model key.", call. = FALSE)
  }
  if (anyDuplicated(predictions[, c("row_id", "model_id"), drop = FALSE])) {
    stop("Predictions contain a duplicate block/model key.", call. = FALSE)
  }
  if (nrow(predictions) != nrow(manifest) * length(model_ids)) {
    stop("Predictions are missing expected block/model keys.", call. = FALSE)
  }

  expected <- manifest[block_position, key_columns, drop = FALSE]
  if (!identical(predictions$mouse, expected$mouse) || !identical(predictions$session, expected$session) ||
      !is.numeric(predictions$block_ix) || !is.numeric(predictions$fold) ||
      anyNA(predictions$block_ix) || anyNA(predictions$fold) ||
      any(predictions$block_ix != expected$block_ix) || any(predictions$fold != expected$fold)) {
    stop("Prediction block identities and fold values must agree with the manifest.", call. = FALSE)
  }
  if (!all(vapply(predictions[numeric_columns], is.numeric, logical(1)))) {
    stop("Prediction outcomes, residuals and squared errors must be numeric.", call. = FALSE)
  }
  scored <- predictions$status %in% c("ok", "warning", "singular") &
    is.finite(predictions$observed_tts) & is.finite(predictions$predicted_tts) &
    is.finite(predictions$residual) & is.finite(predictions$squared_error) & predictions$squared_error >= 0
  errors <- matrix(NA_real_, nrow(manifest), length(model_ids), dimnames = list(NULL, model_ids))
  errors[cbind(block_position[scored], model_position[scored])] <- predictions$squared_error[scored]
  errors
}

# Define the memberships used by both model scores and matched contrasts.
# Args: manifest data.frame(n_blocks, 5) of original block keys and held-out
#   folds. Returns: session table, mouse IDs and lists of row indices for
#   blocks by session/mouse and sessions by mouse. Indices have no units.
make_tts_cv_score_groups <- function(manifest) {
  sessions <- unique(manifest[, c("mouse", "session"), drop = FALSE])
  sessions <- sessions[order(sessions$mouse, sessions$session, method = "radix"), , drop = FALSE]
  mice <- unique(sessions$mouse)
  block_rows <- seq_len(nrow(manifest))
  list(sessions = sessions, mice = mice,
       blocks_by_session = split(block_rows, factor(manifest$session, levels = sessions$session)),
       blocks_by_mouse = split(block_rows, factor(manifest$mouse, levels = mice)),
       sessions_by_mouse = split(seq_len(nrow(sessions)), factor(sessions$mouse, levels = mice)))
}

# Summarize the available squared errors with the same weighting for every fit.
# Args: errors numeric(n_blocks) in choices^2 (NA when unscored), folds numeric
#   vector of test fold IDs aligned to errors, groups from make_tts_cv_score_groups().
# Returns: data.frame(n_sessions + n_mice + 3, p), with MSE in choices^2 for each
#   scope and coverage against the original manifest. Empty groups have NA MSE.
summarize_tts_cv_errors <- function(errors, folds, groups) {
  n_sessions <- nrow(groups$sessions)
  sessions <- data.frame(scope = rep("session", n_sessions), weighting = rep("pooled_blocks", n_sessions),
                         groups$sessions, row.names = NULL)
  sessions <- cbind(sessions, summarize_tts_cv_coverage(errors, folds, groups$blocks_by_session))
  sessions$mse <- vapply(groups$blocks_by_session, mean_tts_cv_available, numeric(1), values = errors)

  mice <- data.frame(scope = rep("mouse", length(groups$mice)), weighting = rep("equal_session", length(groups$mice)),
                     mouse = groups$mice, session = rep(NA_character_, length(groups$mice)))
  mice <- cbind(mice, summarize_tts_cv_coverage(errors, folds, groups$blocks_by_mouse))
  mice$mse <- vapply(groups$sessions_by_mouse, mean_tts_cv_available, numeric(1), values = sessions$mse)

  cohort <- data.frame(scope = "cohort", weighting = c("equal_session", "pooled_blocks", "equal_mouse"),
                       mouse = NA_character_, session = NA_character_)
  cohort_coverage <- summarize_tts_cv_coverage(errors, folds, list(seq_along(errors)))
  cohort <- cbind(cohort, cohort_coverage[rep(1L, 3L), , drop = FALSE])
  cohort$mse <- c(mean_tts_cv_available(seq_along(sessions$mse), sessions$mse),
                  mean_tts_cv_available(seq_along(errors), errors),
                  mean_tts_cv_available(seq_along(mice$mse), mice$mse))
  rbind(sessions, mice, cohort)
}

# Count expected/scored blocks and list affected test folds for each scope.
# Args: errors numeric(n_blocks) in choices^2, folds numeric(n_blocks), and
#   groups list of integer indices into errors/folds. Returns data.frame with
#   one row per group, block counts and comma-separated affected fold IDs.
summarize_tts_cv_coverage <- function(errors, folds, groups) {
  coverage <- data.frame(n_expected = lengths(groups), n_scored = integer(length(groups)),
                         affected_folds = rep("", length(groups)), row.names = NULL)
  for (index in seq_along(groups)) {
    rows <- groups[[index]]
    unscored <- is.na(errors[rows])
    coverage$n_scored[index] <- sum(!unscored)
    coverage$affected_folds[index] <- paste(sort(unique(folds[rows[unscored]])), collapse = ",")
  }
  coverage
}

# Return a mean over available entries in choices^2, or numeric NA if empty.
# Args: rows integer indices and values numeric vector in choices^2 (NA if missing).
mean_tts_cv_available <- function(rows, values) {
  selected <- values[rows]
  if (any(!is.na(selected))) mean(selected, na.rm = TRUE) else NA_real_
}

# Identify scopes with a score on every required block and nonzero support.
# Args: aligned integer vectors of expected and scored block counts. Returns
# an aligned logical vector; counts and flags have no physical units.
tts_cv_complete_coverage <- function(n_expected, n_scored) {
  n_expected > 0L & n_scored == n_expected
}

# Compute reference-minus-candidate improvements on aligned, matched summaries.
# Args: reference/candidate summaries from summarize_tts_cv_errors() built on
#   identical block IDs; model IDs and analysis are character scalars. Returns
#   scope-keyed contrast rows with MSE in choices^2 and RMSE in choices.
summarize_tts_cv_contrast <- function(reference, candidate, reference_model, candidate_model, analysis) {
  complete <- tts_cv_complete_coverage(reference$n_expected, reference$n_scored)
  available <- if (analysis == "primary") complete else reference$n_scored > 0L
  reference_mse <- reference$mse
  candidate_mse <- candidate$mse
  reference_mse[!available] <- candidate_mse[!available] <- NA_real_
  data.frame(reference_model = reference_model, candidate_model = candidate_model, analysis = analysis,
             reference[, c("scope", "weighting", "mouse", "session"), drop = FALSE],
             reference_mse = reference_mse, candidate_mse = candidate_mse,
             mse_improvement = reference_mse - candidate_mse,
             rmse_improvement = sqrt(reference_mse) - sqrt(candidate_mse),
             n_expected = reference$n_expected, n_scored = reference$n_scored,
             status = ifelse(complete, "complete", "incomplete"), affected_folds = reference$affected_folds,
             row.names = NULL)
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

  if (!mixed) return(fit_tts_cv_attempt(result, train, test, formula, design, control = NULL))
  settings <- tts_cv_optimizer_settings()
  first_control <- lme4::lmerControl(optimizer = settings$first, check.rankX = "stop.deficient")
  first <- fit_tts_cv_attempt(result, train, test, formula, design, first_control)
  retry <- NULL
  selected <- first
  optimizer <- settings$first
  if (fit_scope == "fold" && isTRUE(first$retryable)) {
    retry_control <- lme4::lmerControl(optimizer = settings$retry, check.rankX = "stop.deficient",
                                      optCtrl = list(maxfun = settings$retry_maxfun))
    retry <- fit_tts_cv_attempt(result, train, test, formula, design, retry_control)
    if (isTRUE(retry$usable_prediction) && (retry$diagnostics$converged || !isTRUE(first$usable_prediction))) {
      selected <- retry
      optimizer <- settings$retry
    }
  }
  usable <- if (nrow(test)) isTRUE(selected$usable_prediction) else is.finite(selected$diagnostics$n_parameters)
  selected$diagnostics$selected_optimizer <- if (usable) optimizer else NA_character_
  selected$diagnostics <- add_tts_cv_attempt_evidence(selected$diagnostics, "first", settings$first, first$diagnostics)
  if (!is.null(retry)) {
    selected$diagnostics <- add_tts_cv_attempt_evidence(selected$diagnostics, "retry", settings$retry, retry$diagnostics)
  }
  selected$retryable <- selected$usable_prediction <- NULL
  selected
}

# Return the named first and retry optimizer settings for fitting and cache identity.
# Args: none. Returns list of optimizer strings and an integer iteration budget.
tts_cv_optimizer_settings <- function() {
  list(first = "nloptwrap", retry = "bobyqa", retry_maxfun = 100000L)
}

# Fit one attempt on validated rows and predict keyed held-out choices.
# Args: empty fit tables, prepared train/test data.frames and R formula as in
#   fit_tts_cv_model(), captured fixed design, and lmerControl or NULL for OLS.
# Returns: populated fit tables. Mixed attempts also supply retry eligibility
#   and whether at least one correctly keyed finite prediction was produced.
fit_tts_cv_attempt <- function(result, train, test, formula, design, control) {
  mixed <- !is.null(control)
  if (mixed) {
    fitted <- fit_tts_mixed_candidate(formula, train, control)
    model <- fitted$model
    messages <- c(design$messages, fitted$messages)
    if (is.null(model)) result$retryable <- !isTRUE(fitted$identity_failed)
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
      if (!nrow(test)) return(mark_tts_cv_fit_unavailable(result, "convergence_warning", messages))
      result$retryable <- TRUE
    }
  }
  messages <- unique(messages[nzchar(messages)])
  fit_status <- if (!result$diagnostics$converged) "warning" else if (isTRUE(result$diagnostics$singular)) {
    "singular"
  } else if (length(messages)) "warning" else "ok"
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
    result$retryable <- NULL
    return(mark_tts_cv_fit_unavailable(result, "prediction_error", c(messages, "Prediction changed the test row IDs.")))
  }

  estimate <- as.numeric(predicted$value)
  if (mixed) result$usable_prediction <- any(is.finite(estimate))
  residual <- test$tts - estimate
  squared_error <- residual^2
  valid <- is.finite(estimate) & is.finite(residual) & is.finite(squared_error)
  if (fit_status == "ok" && length(predicted$messages)) fit_status <- "warning"
  result$predictions$predicted_tts[valid] <- estimate[valid]
  result$predictions$residual[valid] <- residual[valid]
  result$predictions$squared_error[valid] <- squared_error[valid]
  result$predictions$status <- ifelse(valid, fit_status, "prediction_error")
  result$diagnostics$n_scored <- sum(valid)
  result$diagnostics$status <- if (all(valid)) fit_status else "prediction_error"
  if (any(!valid)) messages <- c(messages, "Nonfinite prediction or error for one or more test blocks.")
  result$diagnostics$message <- paste(unique(messages), collapse = "; ")
  result
}

# Copy one attempted optimizer's own diagnostic evidence into the selected row.
# Args: one-row diagnostic data.frames, prefix and optimizer character scalars.
# Returns: the selected diagnostic row, with unitless attempt metadata.
add_tts_cv_attempt_evidence <- function(diagnostics, prefix, optimizer, attempt) {
  fields <- c("status", "converged", "optimizer_code", "optimizer_message", "message", "gradient_check", "hessian_check")
  evidence <- attempt[fields]
  evidence$optimizer <- optimizer
  diagnostics[paste0(prefix, "_", names(evidence))] <- evidence
  diagnostics
}

# Evaluate fixed-effect rank separately from grouping/covariance support.
# Args: train data.frame(n_train, p) with TTS in choices, nrew in previous
#   rewarded trials, and side already factored right then left. formula is the
#   candidate R formula and mixed logical(1) indicates random terms to strip.
# Returns: list(rank, columns, contrasts). rank/columns are integer counts of
#   estimated and available fixed-design directions, contrasts codes side.
tts_cv_fixed_design_rank <- function(train, formula, mixed) {
  fixed_formula <- if (mixed) reformulas::nobars(formula) else formula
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
    n_train = nrow(train), n_test = nrow(test), n_scored = 0L, n_mice = length(unique(train$mouse)),
    n_sessions = length(unique(train$session)), fixed_rank = NA_integer_, fixed_columns = NA_integer_,
    optimizer_code = NA_integer_, optimizer_message = "", convergence_message = "", converged = FALSE,
    singular = NA, singular_groups = NA_character_, gradient_check = derivative_status,
    gradient_check_reason = derivative_reason, hessian_check = derivative_status,
    hessian_check_reason = derivative_reason, n_parameters = NA_integer_, residual_scale = NA_real_,
    status = "fit_error", message = "", selected_optimizer = NA_character_,
    first_optimizer = NA_character_, first_status = NA_character_, first_converged = NA,
    first_optimizer_code = NA_integer_, first_optimizer_message = NA_character_,
    first_message = NA_character_, first_gradient_check = NA_character_, first_hessian_check = NA_character_,
    retry_optimizer = NA_character_, retry_status = NA_character_, retry_converged = NA,
    retry_optimizer_code = NA_integer_, retry_optimizer_message = NA_character_,
    retry_message = NA_character_, retry_gradient_check = NA_character_, retry_hessian_check = NA_character_,
    stringsAsFactors = FALSE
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
