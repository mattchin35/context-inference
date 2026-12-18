# Acceptance tests for TTS cross-validation scoring on keyed prediction tables.

# Return the absolute path to src/Rcode as a character scalar.
get_tts_cv_score_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Construct a manifest from session-specific lists of held-out fold numbers.
# Args: three-element list of integer fold vectors for A/a1, B/b1, B/b2.
# Returns: data.frame(sum(lengths(folds)), 5), one row per eligible original
# block. Block indices and folds are dimensionless, with a gap between indices.
make_tts_cv_score_manifest <- function(folds) {
  counts <- lengths(folds)
  mouse <- rep(c("A", "B", "B"), times = counts)
  session <- rep(c("a1", "b1", "b2"), times = counts)
  block_ix <- 2L * sequence(counts)
  data.frame(row_id = paste(mouse, session, block_ix, sep = "::"),
             mouse = mouse, session = session, block_ix = block_ix,
             fold = as.integer(unlist(folds)))
}

# Build the normal fit output with independently reordered blocks per model.
# Args: manifest data.frame(n_blocks, 5) as above, residuals named list of
#   numeric(n_blocks) vectors aligned to the manifest, in choices.
# Returns: data.frame(n_blocks * 7, p) with one prediction per block/model,
#   observed/predicted TTS and residual in choices, squared error in choices^2.
make_tts_cv_score_predictions <- function(manifest, residuals) {
  n_blocks <- nrow(manifest)
  block_index <- seq_len(n_blocks)
  rows <- vector("list", length(residuals))
  for (index in seq_along(residuals)) {
    table <- manifest
    table$model_id <- names(residuals)[index]
    table$nrew <- block_index %% 8L
    table$side <- factor(rep(c("right", "left"), length.out = n_blocks), levels = c("right", "left"))
    table$observed_tts <- 100 + block_index
    table$residual <- residuals[[index]]
    table$predicted_tts <- table$observed_tts - table$residual
    table$squared_error <- table$residual^2
    table$status <- "ok"
    order <- ((block_index + index - 1L) %% n_blocks) + 1L
    rows[[index]] <- table[order, ]
  }
  predictions <- do.call(rbind, rows)
  predictions[rev(seq_len(nrow(predictions))), ]
}

# Return six blocks and all seven models for the unequal-session oracle.
# Input: none. Returns named list(manifest, predictions) in fixture units.
make_tts_cv_weighting_fixture <- function() {
  manifest <- make_tts_cv_score_manifest(list(1:2, 1L, 1:3))
  reference <- c(1, 1, 2, 3, 3, 3)
  scales <- c(M1 = 0.5, M2 = 1, M3 = 0.75, M4 = 2, M5 = 1, M6 = 0.9, M7 = 0.8)
  predictions <- make_tts_cv_score_predictions(manifest, lapply(as.list(scales), `*`, reference))
  first_model_rows <- which(predictions$model_id == "M1")
  predictions$status[first_model_rows[1:2]] <- c("singular", "warning")
  list(manifest = manifest, predictions = predictions)
}

# Return a 33-block, ten-fold manifest and keyed predictions with an M4 failure.
# Input: none. Returns named list(manifest, predictions), TTS/residual in choices
# and squared error in choices^2. All expected M4 rows remain present.
make_tts_cv_failed_fold_fixture <- function() {
  manifest <- make_tts_cv_score_manifest(list(1:10, c(1:10, 7L), c(1:10, 2L, 8L)))
  residuals <- rep(list(rep(2, nrow(manifest))), 7L)
  names(residuals) <- paste0("M", 1:7)
  session_index <- match(manifest$session, c("a1", "b1", "b2"))
  residuals$M4 <- c(1, 2, 3)[session_index]
  residuals$M7 <- c(4, 5, 6)[session_index]
  residuals$M7[manifest$fold == 7L] <- 30
  predictions <- make_tts_cv_score_predictions(manifest, residuals)
  failed <- predictions$model_id == "M4" & predictions$fold == 7L
  predictions$status[failed] <- "fit_error"
  predictions[failed, c("predicted_tts", "residual", "squared_error")] <- NA_real_
  list(manifest = manifest, predictions = predictions)
}

# Check that reordered fixture rows retain their keys and all intended failures.
# Input: none. Returns invisible NULL, including at the RED gate.
test_tts_cv_score_fixtures <- function() {
  oracle <- make_tts_cv_weighting_fixture()
  rows <- oracle$predictions[oracle$predictions$model_id == "M5", ]
  match_order <- match(oracle$manifest$row_id, rows$row_id)
  stopifnot(identical(rows$squared_error[match_order], c(1, 1, 4, 9, 9, 9)),
            !identical(rows$row_id, oracle$manifest$row_id))
  fixture <- make_tts_cv_failed_fold_fixture()
  failed <- fixture$predictions$model_id == "M4" & fixture$predictions$fold == 7L
  stopifnot(nrow(fixture$predictions) == 33L * 7L, sum(failed) == 4L,
            setequal(fixture$predictions$session[failed], fixture$manifest$session),
            all(fixture$predictions$status[failed] == "fit_error"),
            all(is.finite(fixture$predictions$observed_tts[failed])),
            all(is.na(fixture$predictions$squared_error[failed])))
  invisible(NULL)
}

# Validate cohort contrast keys and select their three rows in weighting order.
# Args: contrasts data.frame(n_contrasts, p) from score_tts_cv(), reference and
#   candidate character model IDs, analysis character(1), primary or secondary.
# Returns: data.frame(3, p), one row per weighting, with original score units.
select_tts_cv_cohort_contrast <- function(contrasts, reference, candidate, analysis) {
  matched <- contrasts$reference_model == reference & contrasts$candidate_model == candidate &
    contrasts$analysis == analysis & contrasts$scope == "cohort"
  rows <- contrasts[matched, ]
  weightings <- c("equal_session", "pooled_blocks", "equal_mouse")
  stopifnot(nrow(rows) == 3L, setequal(rows$weighting, weightings))
  rows[match(weightings, rows$weighting), ]
}

# Verify all score levels and signed paired contrasts against hand calculations.
# Input: none. Returns invisible NULL. MSE is choices^2; RMSE is choices.
test_tts_cv_score_weighting <- function() {
  fixture <- make_tts_cv_weighting_fixture()
  result <- score_tts_cv(fixture$predictions, fixture$manifest)
  stopifnot(all(c("session_scores", "mouse_scores", "model_scores", "contrasts") %in% names(result)))
  sessions <- result$session_scores
  mice <- result$mouse_scores
  models <- result$model_scores
  score_columns <- c("model_id", "n_expected", "n_scored", "status")
  rmse_columns <- c("rmse_equal_session", "rmse_pooled_blocks", "rmse_equal_mouse")
  stopifnot(is.data.frame(sessions), all(c(score_columns, "mouse", "session", "mse") %in% names(sessions)),
            is.data.frame(mice), all(c(score_columns, "mouse", "mse") %in% names(mice)),
            is.data.frame(models), all(c(score_columns, rmse_columns) %in% names(models)),
            nrow(sessions) == 21L, nrow(mice) == 14L, nrow(models) == 7L,
            !anyDuplicated(sessions[, c("session", "model_id")]),
            !anyDuplicated(mice[, c("mouse", "model_id")]),
            setequal(models$model_id, paste0("M", 1:7)), all(models$status == "complete"),
            all(models$n_expected == 6L), all(models$n_scored == 6L))

  reference_sessions <- sessions[sessions$model_id == "M5", ]
  reference_sessions <- reference_sessions[match(c("a1", "b1", "b2"), reference_sessions$session), ]
  stopifnot(identical(reference_sessions$mouse, c("A", "B", "B")),
            all(reference_sessions$mse == c(1, 4, 9)),
            all(reference_sessions$n_expected == c(2L, 1L, 3L)),
            all(reference_sessions$n_scored == reference_sessions$n_expected))
  reference_mice <- mice[mice$model_id == "M5", ]
  reference_mice <- reference_mice[match(c("A", "B"), reference_mice$mouse), ]
  stopifnot(all(reference_mice$mse == c(1, 6.5)), all(reference_mice$n_expected == c(2L, 4L)),
            all(reference_mice$n_scored == reference_mice$n_expected))
  reference_mse <- c(14 / 3, 33 / 6, 3.75)
  reference <- models[models$model_id == "M5", ]
  candidate <- models[models$model_id == "M1", ]
  stopifnot(isTRUE(all.equal(unlist(reference[rmse_columns], use.names = FALSE), sqrt(reference_mse))),
            isTRUE(all.equal(unlist(candidate[rmse_columns], use.names = FALSE), sqrt(reference_mse) / 2)))

  contrasts <- result$contrasts
  contrast_columns <- c("reference_model", "candidate_model", "analysis", "scope", "weighting", "mouse",
                        "session", "mse_improvement", "rmse_improvement", "n_expected", "n_scored", "status")
  stopifnot(is.data.frame(contrasts), all(contrast_columns %in% names(contrasts)))
  primary <- contrasts[contrasts$analysis == "primary", ]
  actual_pairs <- unique(paste(primary$reference_model, primary$candidate_model))
  stopifnot(setequal(actual_pairs, c("M5 M1", "M2 M1", "M3 M2", "M2 M6", "M6 M7", "M7 M4")),
            all(primary$status == "complete"))

  improvement <- select_tts_cv_cohort_contrast(primary, "M5", "M1", "primary")
  stopifnot(isTRUE(all.equal(improvement$mse_improvement, 0.75 * reference_mse)),
            isTRUE(all.equal(improvement$rmse_improvement, 0.5 * sqrt(reference_mse))),
            all(improvement$n_expected == 6L), all(improvement$n_scored == 6L))
  worse <- select_tts_cv_cohort_contrast(primary, "M3", "M2", "primary")
  stopifnot(isTRUE(all.equal(worse$mse_improvement, (0.75^2 - 1) * reference_mse)),
            all(worse$rmse_improvement < 0))
  pair <- primary[primary$reference_model == "M5" & primary$candidate_model == "M1", ]
  session_pair <- pair[pair$scope == "session", ]
  mouse_pair <- pair[pair$scope == "mouse", ]
  stopifnot(nrow(session_pair) == 3L, nrow(mouse_pair) == 2L)
  session_pair <- session_pair[match(c("a1", "b1", "b2"), session_pair$session), ]
  mouse_pair <- mouse_pair[match(c("A", "B"), mouse_pair$mouse), ]
  stopifnot(identical(session_pair$mouse, c("A", "B", "B")),
            all(session_pair$mse_improvement == 0.75 * c(1, 4, 9)),
            all(mouse_pair$mse_improvement == 0.75 * c(1, 6.5)))
  invisible(NULL)
}

# Check absent primary scores and matched secondary scores for one failed fold.
# Input: none. Returns invisible NULL. Coverage is expressed in eligible blocks.
test_tts_cv_score_failed_fold <- function() {
  fixture <- make_tts_cv_failed_fold_fixture()
  result <- score_tts_cv(fixture$predictions, fixture$manifest)
  sessions <- result$session_scores[result$session_scores$model_id == "M4", ]
  sessions <- sessions[match(c("a1", "b1", "b2"), sessions$session), ]
  mice <- result$mouse_scores[result$mouse_scores$model_id == "M4", ]
  mice <- mice[match(c("A", "B"), mice$mouse), ]
  models <- result$model_scores
  failed <- models[models$model_id == "M4", ]
  stopifnot(all(sessions$status == "incomplete"), all(is.na(sessions$mse)),
            all(sessions$n_expected == c(10L, 11L, 12L)), all(sessions$n_scored == c(9L, 9L, 11L)),
            all(mice$status == "incomplete"), all(is.na(mice$mse)),
            all(mice$n_expected == c(10L, 23L)), all(mice$n_scored == c(9L, 20L)),
            failed$status == "incomplete", failed$n_expected == 33L, failed$n_scored == 29L,
            is.na(failed$rmse_equal_session), is.na(failed$rmse_pooled_blocks), is.na(failed$rmse_equal_mouse),
            all(models$status[models$model_id != "M4"] == "complete"))

  contrasts <- result$contrasts
  primary <- select_tts_cv_cohort_contrast(contrasts, "M7", "M4", "primary")
  unaffected <- select_tts_cv_cohort_contrast(contrasts, "M6", "M7", "primary")
  stopifnot(all(primary$status == "incomplete"), all(is.na(primary$mse_improvement)),
            all(is.na(primary$rmse_improvement)), all(primary$n_expected == 33L), all(primary$n_scored == 29L),
            all(unaffected$status == "complete"), all(is.finite(unaffected$mse_improvement)),
            all(unaffected$n_scored == 33L))

  # The large M7 errors on fold 7 must be excluded from both sides of the pair.
  secondary <- select_tts_cv_cohort_contrast(contrasts, "M7", "M4", "secondary")
  reference_mse <- c(77 / 3, (9 * 16 + 9 * 25 + 11 * 36) / 29, (16 + 30.5) / 2)
  candidate_mse <- c(14 / 3, (9 + 9 * 4 + 11 * 9) / 29, (1 + 6.5) / 2)
  stopifnot(all(secondary$n_expected == 33L), all(secondary$n_scored == 29L),
            all(secondary$affected_folds == "7"),
            isTRUE(all.equal(secondary$mse_improvement, reference_mse - candidate_mse)),
            isTRUE(all.equal(secondary$rmse_improvement, sqrt(reference_mse) - sqrt(candidate_mse))))
  selected <- contrasts$analysis == "secondary" & contrasts$scope == "session" &
    contrasts$reference_model == "M7" & contrasts$candidate_model == "M4"
  session_pair <- contrasts[selected, ]
  stopifnot(nrow(session_pair) == 3L)
  session_pair <- session_pair[match(c("a1", "b1", "b2"), session_pair$session), ]
  stopifnot(identical(session_pair$mouse, c("A", "B", "B")),
            all(session_pair$n_expected == c(10L, 11L, 12L)),
            all(session_pair$n_scored == c(9L, 9L, 11L)),
            all(session_pair$affected_folds == "7"),
            all(session_pair$mse_improvement == c(15, 21, 27)))
  invisible(NULL)
}

# Check a second invalid score removes its ID from both sides of the contrast.
# Input: none. Returns invisible NULL. Finite, valid pairs retain trial units.
test_tts_cv_score_two_incomplete_candidates <- function() {
  fixture <- make_tts_cv_failed_fold_fixture()
  rows <- fixture$predictions
  missing_id <- fixture$manifest$row_id[fixture$manifest$session == "b2" & fixture$manifest$fold == 5L]
  wrong <- rows$row_id == missing_id & rows$model_id == "M7"
  high <- rows$row_id == missing_id & rows$model_id == "M4"
  stopifnot(sum(wrong) == 1L, sum(high) == 1L, rows$status[wrong] == "ok")
  rows$squared_error[wrong] <- Inf
  rows$residual[high] <- 80
  rows$predicted_tts[high] <- rows$observed_tts[high] - rows$residual[high]
  rows$squared_error[high] <- rows$residual[high]^2
  result <- score_tts_cv(rows, fixture$manifest)
  pair <- select_tts_cv_cohort_contrast(result$contrasts, "M7", "M4", "secondary")
  affected <- strsplit(gsub("[[:space:]]", "", pair$affected_folds[1L]), "[,;]")[[1L]]
  stopifnot(all(pair$n_expected == 33L), all(pair$n_scored == 28L), setequal(affected, c("5", "7")),
            isTRUE(all.equal(pair$mse_improvement, c(21, (9 * 15 + 9 * 21 + 10 * 27) / 28, 19.5))))
  invisible(NULL)
}

# Check the display intersection, the zero-score exception and empty support.
# Input: none. Returns invisible NULL. RMSE is in choices, counts are blocks.
test_tts_cv_score_common_blocks <- function() {
  fixture <- make_tts_cv_failed_fold_fixture()
  rows <- fixture$predictions
  rows$status[rows$model_id == "M7" & rows$session == "b2" & rows$fold == 5L] <- "prediction_error"
  rows$status[rows$model_id == "M6" & rows$session == "a1" & rows$fold == 1L] <- "prediction_error"
  rows$status[rows$model_id == "M1"] <- "fit_error"
  rows$status[rows$model_id == "M5"] <- "warning"
  result <- score_tts_cv(rows, fixture$manifest)
  models <- result$model_scores
  common_rmse <- c("rmse_common_equal_session", "rmse_common_pooled_blocks", "rmse_common_equal_mouse")
  stopifnot(all(c("n_common", common_rmse) %in% names(models)))
  participating <- models$n_scored > 0L
  stopifnot(all(models$n_common[participating] == 27L), all(models$n_expected == 33L),
            all(is.finite(as.matrix(models[participating, common_rmse]))),
            all(is.na(as.matrix(models[!participating, common_rmse]))))
  m4 <- models[models$model_id == "M4", common_rmse]
  expected_mse <- c(14 / 3, (8 + 9 * 4 + 10 * 9) / 27, (1 + 6.5) / 2)
  stopifnot(isTRUE(all.equal(unlist(m4, use.names = FALSE), sqrt(expected_mse))))
  pair <- select_tts_cv_cohort_contrast(result$contrasts, "M7", "M4", "secondary")
  stopifnot(all(pair$n_scored == 28L), models$n_scored[models$model_id == "M5"] == 33L,
            models$rmse_equal_session[models$model_id == "M5"] == 2)

  rows$status[rows$model_id == "M2" & rows$fold != 1L] <- "prediction_error"
  rows$status[rows$model_id == "M3" & rows$fold != 2L] <- "prediction_error"
  models <- score_tts_cv(rows, fixture$manifest)$model_scores
  stopifnot(all(models$n_common[models$n_scored > 0L] == 0L),
            all(is.na(as.matrix(models[common_rmse]))))
  invisible(NULL)
}

# Evaluate an expression in the caller and require an explicit key/coverage error.
# Args: unevaluated expression and character regex. Returns invisible NULL.
expect_tts_cv_score_error <- function(expression, pattern) {
  failure <- tryCatch(eval(substitute(expression), parent.frame()), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Require one row per block/model and metadata consistent with the manifest.
# Input: none. Returns invisible NULL.
test_tts_cv_score_invalid_keys <- function() {
  fixture <- make_tts_cv_failed_fold_fixture()
  predictions <- fixture$predictions
  manifest <- fixture$manifest
  expect_tts_cv_score_error(score_tts_cv(predictions[-1L, ], manifest), "missing|expected|coverage|key")
  expect_tts_cv_score_error(score_tts_cv(rbind(predictions, predictions[1L, ]), manifest), "duplicate|unique|key")
  wrong_fold <- predictions
  wrong_fold$fold[1L] <- if (predictions$fold[1L] == 1L) 2L else 1L
  expect_tts_cv_score_error(score_tts_cv(wrong_fold, manifest), "fold|manifest|key")
  wrong_id <- predictions
  wrong_id$row_id[1L] <- "unknown-block"
  expect_tts_cv_score_error(score_tts_cv(wrong_id, manifest), "unknown|missing|expected|key|row_id")
  invisible(NULL)
}

source(file.path(get_tts_cv_score_test_root(), "tts_cv.R"))
test_tts_cv_score_fixtures()
if (!exists("score_tts_cv", mode = "function")) {
  stop("Missing TTS CV scoring function: score_tts_cv", call. = FALSE)
}

test_tts_cv_score_weighting()
test_tts_cv_score_failed_fold()
test_tts_cv_score_two_incomplete_candidates()
test_tts_cv_score_common_blocks()
test_tts_cv_score_invalid_keys()
cat("All TTS CV scoring tests passed.\n")
