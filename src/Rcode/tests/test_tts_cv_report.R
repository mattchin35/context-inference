# Acceptance tests for reports generated only from saved TTS CV results.

# Return the absolute src/Rcode directory from this Rscript invocation.
# Input: none. Output: character(1) filesystem path.
get_tts_cv_report_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Create a compact saved-results fixture without fitting any experimental data.
# Input: run_dir character(1) existing scratch directory. Output: paths to the
# five numeric CSVs plus completion marker; TTS and RMSE are choices, nrew is
# previous rewarded trials, and the incomplete RMSE is deliberately NA.
write_tts_cv_report_fixture <- function(run_dir) {
  manifest <- data.frame(
    row_id = paste0("A::s1::", c(1, 2, 4, 7)), mouse = "A", session = "s1",
    block_ix = c(1, 2, 4, 7), fold = c(1, 2, 1, 2),
    nrew = c(0, 1, 2, 0), side = c("right", "left", "right", "left"),
    observed_tts = c(1, 2, 10, 40)
  )
  models <- c("M1", "M2", "M3", "M4", "M5", "M6", "M7")
  errors <- c(M1 = 1, M2 = 2, M3 = 3, M4 = 4, M5 = 5, M6 = 6, M7 = 7)
  predictions <- do.call(rbind, lapply(models, function(model_id) {
    residual <- rep(errors[[model_id]], nrow(manifest))
    if (model_id == "M4") residual[4] <- NA_real_
    data.frame(manifest[c("row_id", "mouse", "session", "block_ix", "fold", "nrew", "side")],
      model_id = model_id, observed_tts = manifest$observed_tts,
      predicted_tts = manifest$observed_tts - residual, residual = residual,
      squared_error = residual^2,
      status = ifelse(is.finite(residual), "ok", "prediction_error"))
  }))
  rmse <- unname(errors[models])
  rmse[models == "M4"] <- NA_real_
  model_scores <- data.frame(model_id = models,
    rmse_equal_session = rmse, rmse_pooled_blocks = rmse, rmse_equal_mouse = rmse,
    n_expected = 4L, n_scored = c(rep(4L, 3), 3L, rep(4L, 3)),
    status = c(rep("complete", 3), "incomplete", rep("complete", 3)),
    affected_folds = c(rep("", 3), "2", rep("", 3)))
  contrasts <- do.call(rbind, lapply(c("cohort", "session", "mouse"), function(scope) {
    weighting <- if (scope == "session") "pooled_blocks" else "equal_session"
    reference_mse <- c(25, 4, 9, 4, 36, NA_real_)
    candidate_mse <- c(1, 1, 4, 36, 49, NA_real_)
    data.frame(reference_model = c("M5", "M2", "M3", "M2", "M6", "M7"),
      candidate_model = c("M1", "M1", "M2", "M6", "M7", "M4"),
      analysis = "primary", scope = scope, weighting = weighting,
      mouse = if (scope == "cohort") NA_character_ else "A",
      session = if (scope == "session") "s1" else NA_character_,
      reference_mse = reference_mse, candidate_mse = candidate_mse,
      mse_improvement = reference_mse - candidate_mse,
      rmse_improvement = sqrt(reference_mse) - sqrt(candidate_mse),
      n_expected = 4L, n_scored = c(4L, 4L, 4L, 4L, 4L, 3L),
      status = c(rep("complete", 5), "incomplete"), affected_folds = c(rep("", 5), "2"))
  }))
  cohort_contrasts <- contrasts[contrasts$scope == "cohort", ]
  contrasts <- rbind(contrasts, transform(cohort_contrasts, weighting = "pooled_blocks"),
    transform(cohort_contrasts, weighting = "equal_mouse"))
  session_scores <- model_scores[, c("model_id", "n_expected", "n_scored", "status", "affected_folds")]
  session_scores$mouse <- "A"
  session_scores$session <- "s1"
  session_scores$mse <- rmse^2
  tables <- list(fold_manifest = manifest, predictions = predictions, model_scores = model_scores,
                 session_scores = session_scores, contrasts = contrasts)
  for (name in names(tables)) {
    utils::write.csv(tables[[name]], file.path(run_dir, paste0(name, ".csv")), row.names = FALSE)
  }
  saveRDS(list(fixture = TRUE), file.path(run_dir, "complete.rds"))
  invisible(file.path(run_dir, paste0(names(tables), ".csv")))
}

# Check that all requested figure topics are represented by captions/source data.
# Args: manifest data.frame with figure_id, path, source_path, caption_path,
#   status columns. Returns invisible TRUE or stops with an acceptance failure.
check_tts_cv_report_manifest <- function(manifest, run_dir) {
  required <- c("figure_id", "path", "source_path", "caption_path", "status")
  stopifnot(is.data.frame(manifest), all(required %in% names(manifest)), nrow(manifest) > 0L)
  stopifnot(all(file.exists(manifest$path)), all(file.exists(manifest$source_path)),
            all(file.exists(manifest$caption_path)), all(manifest$status == "written"))
  stopifnot(all(grepl(file.path(run_dir, "figures"), manifest$path, fixed = TRUE)))
  caption_lines <- lapply(manifest$caption_path, readLines, warn = FALSE)
  captions <- paste(unlist(caption_lines, use.names = FALSE), collapse = "\n")
  topics <- c("pooled", "equal-session", "equal-mouse", "session", "mouse",
              "residual", "block", "reward", "side", "long-latency")
  stopifnot(all(vapply(topics, function(topic) grepl(topic, captions, ignore.case = TRUE), logical(1))))
  stopifnot(grepl("M4", captions, fixed = TRUE), grepl("incomplete", captions, ignore.case = TRUE))
  stopifnot(grepl("4 held-out blocks", captions, fixed = TRUE))
  invisible(TRUE)
}

# Exercise sourceable and CLI report entry points using only the saved fixture.
# Input: none. Output: invisible TRUE on success; nonzero Rscript on failure.
test_tts_cv_saved_report <- function() {
  root <- get_tts_cv_report_test_root()
  report_file <- file.path(root, "plot_tts_cv.R")
  stopifnot(file.exists(report_file))
  source(report_file, local = .GlobalEnv)
  scratch_root <- file.path(dirname(dirname(root)), "data", "tts_cv_report_test")
  dir.create(scratch_root, recursive = TRUE, showWarnings = FALSE)
  run_dir <- tempfile("saved_run_", tmpdir = scratch_root)
  dir.create(run_dir)
  on.exit(unlink(run_dir, recursive = TRUE, force = TRUE), add = TRUE)
  write_tts_cv_report_fixture(run_dir)
  source_paths <- c("fold_manifest.csv", "predictions.csv", "model_scores.csv", "session_scores.csv", "contrasts.csv")
  source_before <- tools::md5sum(file.path(run_dir, source_paths))

  first <- plot_tts_cv(run_dir)
  check_tts_cv_report_manifest(first, run_dir)
  stopifnot(any(grepl("equal.session", first$figure_id, ignore.case = TRUE)) ||
            any(grepl("rmse", first$figure_id, ignore.case = TRUE)))
  score_csv <- utils::read.csv(file.path(run_dir, "model_scores.csv"), check.names = FALSE)
  exported <- utils::read.csv(first$source_path[grepl("model_scores", first$source_path)][1], check.names = FALSE)
  stopifnot(isTRUE(all.equal(exported$rmse_equal_session, score_csv$rmse_equal_session)))
  contrast_csv <- utils::read.csv(file.path(run_dir, "contrasts.csv"), check.names = FALSE)
  paired <- tts_cv_paired_gain_data(contrast_csv)
  stopifnot(identical(unique(paired$weighting[paired$scope == "cohort"]), "equal_session"))
  m2_m1 <- paired$reference_model == "M2" & paired$candidate_model == "M1"
  stopifnot(identical(unique(paired$comparison[m2_m1]), "M2 MSE \u2212 M1 MSE"))
  contrast_export <- utils::read.csv(first$source_path[grepl("contrasts", first$source_path)][1], check.names = FALSE)
  stopifnot(identical(names(contrast_export), c("reference_model", "candidate_model", "analysis", "scope",
    "weighting", "mouse", "session", "reference_mse", "candidate_mse", "mse_improvement",
    "rmse_improvement", "n_expected", "n_scored", "status", "affected_folds")))
  original <- head(contrast_export, nrow(contrast_csv))
  stopifnot(isTRUE(all.equal(original$mse_improvement, contrast_csv$mse_improvement)))
  stopifnot(all(c("cohort", "session", "mouse") %in% contrast_export$scope))
  stopifnot(contrast_export$mse_improvement[contrast_export$reference_model == "M2" &
    contrast_export$candidate_model == "M6"][1] < 0)
  stopifnot(is.na(score_csv$rmse_equal_session[score_csv$model_id == "M4"]))

  extra <- subset(contrast_export, reference_model == "M2" & scope == "cohort" & weighting == "equal_session")
  m7 <- subset(extra, candidate_model == "M7" & analysis == "primary")
  m4_primary <- subset(extra, candidate_model == "M4" & analysis == "primary")
  m4_matched <- subset(extra, candidate_model == "M4" & analysis == "secondary")
  stopifnot(nrow(m7) == 1L, m7$n_scored == 4L, m7$mse_improvement == -45, m7$rmse_improvement == -5,
            nrow(m4_primary) == 1L, m4_primary$status == "incomplete", is.na(m4_primary$mse_improvement),
            nrow(m4_matched) == 1L, m4_matched$n_expected == 4L, m4_matched$n_scored == 3L,
            m4_matched$mse_improvement == -12)

  strip <- utils::read.csv(first$source_path[first$figure_id == "session_rmse_by_model"])
  stopifnot(identical(strip$model_id, c("M1", "M2", "M3", "M5", "M6", "M7")),
            all(strip$session == "s1"), identical(as.numeric(strip$rmse), c(1, 2, 3, 5, 6, 7)))
  curve <- utils::read.csv(first$source_path[first$figure_id == "m3_m2_cumulative_gain"])
  stopifnot(identical(as.numeric(curve$cumulative_mse), c(1.25, 2.5, 3.75, 5)))

  second <- plot_tts_cv(run_dir)
  check_tts_cv_report_manifest(second, run_dir)
  stopifnot(!identical(first$path, second$path))
  stopifnot(identical(source_before, tools::md5sum(file.path(run_dir, source_paths))))
  stopifnot(all(file.exists(second$path)), all(file.exists(second$caption_path)))

  cli_output <- system2(file.path(R.home("bin"), "Rscript"),
    c(shQuote(report_file), "--run-dir", shQuote(run_dir)), stdout = TRUE, stderr = TRUE)
  cli_status <- attr(cli_output, "status")
  if (is.null(cli_status)) cli_status <- 0L
  stopifnot(cli_status == 0L)
  invisible(TRUE)
}

# Render retry evidence and the common-block series from saved tables.
# Input: none. Returns invisible NULL. RMSE is in choices.
test_tts_cv_report_retry <- function() {
  root <- get_tts_cv_report_test_root()
  run_dir <- tempfile("retry_tts_cv_", tmpdir = file.path(dirname(dirname(root)), "data"))
  stopifnot(dir.create(run_dir))
  on.exit(unlink(run_dir, recursive = TRUE))
  write_tts_cv_report_fixture(run_dir)
  path <- file.path(run_dir, "model_scores.csv")
  scores <- utils::read.csv(path)
  scores$n_common <- 3L
  common <- seq_len(nrow(scores))
  common[scores$model_id == "M3"] <- 2
  for (weighting in c("equal_session", "pooled_blocks", "equal_mouse")) {
    scores[[paste0("rmse_common_", weighting)]] <- common
  }
  utils::write.csv(scores, path, row.names = FALSE)
  predictions_path <- file.path(run_dir, "predictions.csv")
  predictions <- utils::read.csv(predictions_path)
  m3 <- which(predictions$model_id == "M3")
  predictions$residual[m3] <- c(2, 2, 2, sqrt(24))
  predictions$predicted_tts[m3] <- predictions$observed_tts[m3] - predictions$residual[m3]
  predictions$squared_error[m3] <- predictions$residual[m3]^2
  predictions$status[predictions$model_id == "M2" & predictions$fold == 1L] <- "warning"
  utils::write.csv(predictions, predictions_path, row.names = FALSE)
  diagnostics <- data.frame(model_id = c("M1", "M2", "M4"), fold = c(2L, 1L, 2L),
    fit_scope = "fold", status = c("ok", "warning", "prediction_error"),
    converged = c(TRUE, FALSE, TRUE), selected_optimizer = c("bobyqa", "nloptwrap", "nloptwrap"),
    first_optimizer = "nloptwrap", first_status = c("convergence_warning", "convergence_warning", "ok"),
    retry_optimizer = c("bobyqa", "bobyqa", NA), retry_status = c("ok", "convergence_warning", NA),
    n_scored = c(2L, 2L, 1L), n_test = 2L)
  utils::write.csv(diagnostics, file.path(run_dir, "diagnostics.csv"), row.names = FALSE)

  report <- plot_tts_cv(run_dir)
  figure <- report[report$figure_id == "rmse_weightings", ]
  exported <- utils::read.csv(figure$source_path)
  stopifnot(all(c("n_common", "rmse_common_equal_session") %in% names(exported)),
            all(exported$n_common == 3L),
            exported$rmse_common_equal_session[exported$model_id == "M3"] == 2)
  for (id in c("rmse_weightings", "session_rmse_by_model")) {
    caption <- paste(readLines(report$caption_path[report$figure_id == id]), collapse = " ")
    stopifnot(grepl("M1.*retry.*2", caption, ignore.case = TRUE),
              grepl("M2.*warn.*1", caption, ignore.case = TRUE))
  }
  caption <- paste(readLines(figure$caption_path), collapse = " ")
  stopifnot(grepl("common[ -]blocks?", caption, ignore.case = TRUE), grepl("3.*4.*block", caption))
  invisible(NULL)
}

# A completed run whose predictions all failed still has a readable report.
# Input: none. Output: invisible TRUE or an acceptance failure.
test_tts_cv_report_without_scores <- function() {
  root <- get_tts_cv_report_test_root()
  run_dir <- tempfile("unavailable_tts_cv_", tmpdir = file.path(dirname(dirname(root)), "data"))
  stopifnot(dir.create(run_dir))
  on.exit(unlink(run_dir, recursive = TRUE))
  write_tts_cv_report_fixture(run_dir)
  for (name in c("predictions", "model_scores", "session_scores", "contrasts")) {
    path <- file.path(run_dir, paste0(name, ".csv"))
    table <- utils::read.csv(path)
    if (name == "predictions") {
      value_columns <- c("predicted_tts", "residual", "squared_error")
      table$status <- "prediction_error"
    } else {
      value_columns <- if (name == "model_scores") {
        c("rmse_equal_session", "rmse_pooled_blocks", "rmse_equal_mouse")
      } else if (name == "session_scores") "mse" else c("reference_mse", "candidate_mse", "mse_improvement", "rmse_improvement")
      table$n_scored <- 0L
      table$status <- "incomplete"
    }
    for (column in value_columns) table[[column]] <- NA_real_
    utils::write.csv(table, path, row.names = FALSE)
  }
  report <- plot_tts_cv(run_dir)
  check_tts_cv_report_manifest(report, run_dir)
  invisible(TRUE)
}

# Quartiles use per-session RMSE in choices, with unavailable rows excluded.
# Input: none. Output: invisible NULL or an acceptance failure.
test_tts_cv_session_rmse_summary <- function() {
  scores <- data.frame(model_id = "M2", mouse = "A", session = paste0("s", 1:5),
    mse = c(1, 4, 9, 25, NA_real_), n_expected = 3L, n_scored = c(3L, 3L, 3L, 3L, 1L),
    status = c(rep("complete", 4), "incomplete"))
  result <- tts_cv_session_rmse_data(scores)
  stopifnot(identical(result$points$rmse, c(1, 2, 3, 5)),
            result$quartiles$q1 == 1.75, result$quartiles$median == 2.5, result$quartiles$q3 == 3.5)
}

# Tail contributions keep the original session weights as each TTS is included.
# Input: none. Output: invisible NULL or an acceptance failure.
test_tts_cv_cumulative_gain_weighting <- function() {
  manifest <- data.frame(row_id = c("a1", "a2", "b1"), session = c("a", "a", "b"))
  blocks <- data.frame(row_id = manifest$row_id, reference_model = "M3", candidate_model = "M2",
                       observed_tts = c(0, 100, 3), gain_mse = c(4, -12, 6))
  result <- tts_cv_m3_m2_cumulative_data(blocks, manifest)
  stopifnot(identical(result$observed_tts, c(0, 3, 100)),
            identical(result$cumulative_mse, c(1, 4, 1)),
            nrow(tts_cv_m3_m2_cumulative_data(blocks[-1L, ], manifest)) == 0L)
}

test_tts_cv_saved_report()
test_tts_cv_report_retry()
test_tts_cv_report_without_scores()
test_tts_cv_session_rmse_summary()
test_tts_cv_cumulative_gain_weighting()
