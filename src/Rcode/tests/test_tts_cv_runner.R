# Acceptance tests for the TTS CV runner, saved results and resumable checkpoints.

# Return the absolute path to src/Rcode as a character scalar.
get_tts_cv_runner_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Load the runner into an isolated environment so tests can simulate interruption.
# Args: rcode_dir character(1) path to src/Rcode. Returns an R environment.
source_tts_cv_runner <- function(rcode_dir) {
  runner <- new.env(parent = globalenv())
  source(file.path(rcode_dir, "run_tts_cv.R"), local = runner)
  runner
}

# Generate one auditable synthetic cohort with a four-block limiting session.
# Args: runner environment exposing prepare_tts_blocks(). Returns named list of
#   prepared blocks, audit and sessions data.frames. Each block has a session-
#   local index, TTS in choices and preceding rewards of rewarded trials.
make_tts_cv_runner_fixture <- function(runner) {
  counts <- c(4L, 11L, 12L, 10L)
  rows <- vector("list", length(counts))
  for (index in seq_along(counts)) {
    block <- seq_len(counts[index] + 2L)
    reward_order <- c(2, 6, 1, 4, 7, 3, 5, 8, 4, 2, 7, 9, 3, 5)
    reward <- reward_order[block]
    side <- rep(c("right_uncued", "left_uncued"), length.out = length(block))
    tts <- 5 + index + ((block + index) %% 5) + as.integer(side == "left_uncued")
    tts[length(tts)] <- NA_real_
    rows[[index]] <- data.frame(mouse = if (index <= 2L) "mouse_a" else "mouse_b",
                                session = paste0("session_", index), block_ix = 2L * (block - 1L),
                                block_type = side, trials_to_correct = tts,
                                prev_n_rewarded = c(NA_real_, reward[-length(reward)]))
  }
  prepared <- runner$prepare_tts_blocks(do.call(rbind, rows))
  prepared$sessions <- unique(prepared$audit[, c("mouse", "session")])
  prepared$sessions$input_csv <- paste0("synthetic_", seq_len(nrow(prepared$sessions)), ".csv")
  prepared
}

# Create a new cohort directory containing the three fixture CSV tables.
# Args: directory character(1) scratch path, fixture named list as above.
# Returns: directory as a character scalar; original TTS/reward units unchanged.
write_tts_cv_runner_fixture <- function(directory, fixture) {
  stopifnot(dir.create(directory))
  utils::write.csv(fixture$blocks, file.path(directory, "blocks.csv"), row.names = FALSE)
  utils::write.csv(fixture$audit, file.path(directory, "audit.csv"), row.names = FALSE)
  utils::write.csv(fixture$sessions, file.path(directory, "session_paths.csv"), row.names = FALSE)
  directory
}

# Compute independent SHA-256 values for the three required input CSVs.
# Args: directory character(1) cohort filesystem path. Returns named character(3).
read_tts_cv_runner_input_hashes <- function(directory) {
  filenames <- c("blocks.csv", "audit.csv", "session_paths.csv")
  result <- system2("sha256sum", shQuote(file.path(directory, filenames)), stdout = TRUE)
  stopifnot(is.null(attr(result, "status")), length(result) == length(filenames),
            all(grepl("^[0-9a-f]{64} ", result)))
  stats::setNames(substr(result, 1L, 64L), filenames)
}

# Check the synthetic fixture before the feature gate so RED reaches the runner.
# Args: fixture as above. Returns invisible NULL. Counts are eligible blocks.
test_tts_cv_runner_fixture <- function(fixture) {
  counts <- table(fixture$blocks$session)
  stopifnot(identical(as.integer(counts), c(4L, 11L, 12L, 10L)),
            nrow(fixture$audit) == nrow(fixture$blocks) + 8L,
            identical(fixture$blocks$row_id, fixture$audit$row_id[fixture$audit$included]),
            identical(levels(fixture$blocks$side), c("right", "left")))
  invisible(NULL)
}

# Check dry run and CLI enumeration without creating outputs or training fits.
# Args: runner environment, cohort and scratch directory character(1) paths,
#   and rcode_dir character(1) script directory. Returns the dry-run plan list.
test_tts_cv_runner_dry_run <- function(runner, cohort, scratch, rcode_dir) {
  fold_fit <- runner$fit_tts_cv_fold
  full_fit <- runner$fit_tts_cv_full
  on.exit({
    runner$fit_tts_cv_fold <- fold_fit
    runner$fit_tts_cv_full <- full_fit
  })
  # Either invocation of a fit makes this dry run fail immediately.
  runner$fit_tts_cv_fold <- function(...) stop("dry run invoked a fold fit")
  runner$fit_tts_cv_full <- function(...) stop("dry run invoked a full-data fit")
  output <- file.path(scratch, "dry_output")
  planned <- runner$run_tts_cv(cohort, output, seed = 11L, requested_k = 9L, workers = 1L, dry_run = TRUE)
  stopifnot(!file.exists(output), isTRUE(planned$feasible), planned$requested_k == 9L, planned$used_k == 4L,
            nrow(planned$manifest) == 37L, nrow(planned$training_support) == 32L,
            identical(planned$support$session[planned$support$limiting], "session_1"))
  fit_plan <- planned$fit_plan
  stopifnot(is.data.frame(fit_plan), nrow(fit_plan) == 35L,
            all(c("fit_scope", "fold", "model_id", "formula") %in% names(fit_plan)),
            !anyDuplicated(fit_plan[, c("fit_scope", "fold", "model_id")]),
            setequal(fit_plan$model_id, paste0("M", 1:7)))
  fold_fits <- fit_plan[fit_plan$fit_scope == "fold", ]
  full_fits <- fit_plan[fit_plan$fit_scope == "full_data", ]
  stopifnot(nrow(fold_fits) == 28L, setequal(fold_fits$fold, 1:4),
            nrow(full_fits) == 7L, all(is.na(full_fits$fold)))

  different_request <- runner$run_tts_cv(cohort, output, seed = 11L, requested_k = 8L,
                                        workers = 1L, dry_run = TRUE)
  manifest_keys <- c("row_id", "mouse", "session", "block_ix", "fold")
  stopifnot(different_request$requested_k == 8L, different_request$used_k == 4L,
            identical(different_request$manifest[manifest_keys], planned$manifest[manifest_keys]),
            !file.exists(output))
  cli_output <- file.path(scratch, "cli_dry_output")
  cli_args <- c(file.path(rcode_dir, "run_tts_cv.R"), "--cohort-dir", cohort,
                "--output-root", cli_output, "--seed", "11", "--folds", "9",
                "--workers", "1", "--dry-run")
  cli <- system2(file.path(R.home("bin"), "Rscript"), shQuote(cli_args), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(cli, "status")), length(cli) > 0L, !file.exists(cli_output))
  planned
}

# Check the key/score/provenance contract of a completed run on disk.
# Args: runner environment, directory and cohort path character scalars, and
#   planned dry-run list for the same synthetic snapshot. Returns invisible NULL.
check_tts_cv_saved_run <- function(runner, directory, cohort, planned) {
  required <- c("fold_manifest.csv", "predictions.csv", "session_scores.csv", "mouse_scores.csv",
                "model_scores.csv", "contrasts.csv", "diagnostics.csv", "variance_components.csv",
                "cohort_audit.csv", "session_support.csv", "training_support.csv", "run.log", "SUMMARY.md",
                "complete.rds", "metadata.rds", "scripts/run_tts_cv.R", "scripts/tts_cv.R")
  stopifnot(is.character(directory), length(directory) == 1L,
            identical(directory, normalizePath(directory, mustWork = TRUE)),
            all(file.exists(file.path(directory, required))))
  manifest <- utils::read.csv(file.path(directory, "fold_manifest.csv"))
  predictions <- utils::read.csv(file.path(directory, "predictions.csv"))
  diagnostics <- utils::read.csv(file.path(directory, "diagnostics.csv"), na.strings = c("", "NA"))
  variance <- utils::read.csv(file.path(directory, "variance_components.csv"))
  models <- utils::read.csv(file.path(directory, "model_scores.csv"))
  audit <- utils::read.csv(file.path(directory, "cohort_audit.csv"))
  frozen_audit <- utils::read.csv(file.path(cohort, "audit.csv"))
  key_cols <- c("row_id", "mouse", "session", "block_ix", "fold")
  fit_keys <- with(diagnostics, paste(fit_scope, fold, model_id))
  planned_fit_keys <- with(planned$fit_plan, paste(fit_scope, fold, model_id))
  stopifnot(identical(manifest$row_id, planned$manifest$row_id),
            isTRUE(all.equal(manifest[key_cols], planned$manifest[key_cols], check.attributes = FALSE)),
            nrow(predictions) == nrow(manifest) * 7L,
            !anyDuplicated(predictions[, c("model_id", "row_id")]),
            setequal(predictions$model_id, paste0("M", 1:7)),
            setequal(audit$row_id, frozen_audit$row_id),
            setequal(audit$row_id[audit$included], manifest$row_id),
            nrow(diagnostics) == nrow(planned$fit_plan),
            !anyDuplicated(fit_keys), setequal(fit_keys, planned_fit_keys),
            nrow(diagnostics[diagnostics$fit_scope == "full_data", ]) == 7L,
            all(is.na(diagnostics$fold[diagnostics$fit_scope == "full_data"])),
            all(c("fit_scope", "fold", "model_id", "grp", "var1", "var2", "vcov", "sdcor") %in% names(variance)))
  model_m5 <- models[models$model_id == "M5", ]
  rebuilt <- runner$score_tts_cv(predictions, manifest)$model_scores
  common_cols <- c("n_common", "rmse_common_equal_session", "rmse_common_pooled_blocks", "rmse_common_equal_mouse")
  score_cols <- c("model_id", "rmse_equal_session", "rmse_pooled_blocks", "rmse_equal_mouse",
                  "n_expected", "n_scored", "status", common_cols)
  attempt_cols <- c("selected_optimizer", "first_optimizer", "first_status", "first_optimizer_code",
                    "first_message", "first_gradient_check", "first_hessian_check", "retry_optimizer",
                    "retry_status", "retry_optimizer_code", "retry_message", "retry_gradient_check",
                    "retry_hessian_check")
  stopifnot(all(score_cols %in% names(models)), all(attempt_cols %in% names(diagnostics)))
  models[common_cols] <- lapply(models[common_cols], as.numeric)
  stopifnot(model_m5$status == "complete", model_m5$n_expected == nrow(manifest),
            model_m5$n_scored == nrow(manifest), is.finite(model_m5$rmse_equal_session),
            isTRUE(all.equal(models[score_cols], rebuilt[match(models$model_id, rebuilt$model_id), score_cols],
                             check.attributes = FALSE)))
  key <- readRDS(file.path(directory, "metadata.rds"))$cache_key
  hashes <- read_tts_cv_runner_input_hashes(cohort)
  stopifnot(key$seed == 11L, key$requested_k == planned$requested_k, key$used_k == planned$used_k,
            identical(key$input_sha256[names(hashes)], hashes),
            key$analysis_version != "tts_cv_v1",
            key$package_versions[["minqa"]] == as.character(utils::packageVersion("minqa")),
            all(c("nloptwrap", "bobyqa", "100000") %in% as.character(unlist(key$optimizer_settings))),
            any(grepl("](diagnostics.csv)", readLines(file.path(directory, "SUMMARY.md")), fixed = TRUE)))

  for (fold in seq_len(planned$used_k)) {
    checkpoint <- readRDS(file.path(directory, "folds", sprintf("fold_%03d.rds", fold)))
    stopifnot(all(c("fold", "predictions", "diagnostics", "variance_components") %in% names(checkpoint)),
              checkpoint$fold == fold, nrow(checkpoint$diagnostics) == 7L,
              all(checkpoint$predictions$fold == fold), setequal(checkpoint$predictions$model_id, paste0("M", 1:7)),
              nrow(checkpoint$predictions) == 7L * sum(manifest$fold == fold),
              !anyDuplicated(checkpoint$predictions[, c("model_id", "row_id")]),
              setequal(checkpoint$predictions$row_id, manifest$row_id[manifest$fold == fold]))
    saved_diagnostics <- diagnostics[diagnostics$fit_scope == "fold" & diagnostics$fold == fold, ]
    stopifnot(isTRUE(all.equal(saved_diagnostics$selected_optimizer, checkpoint$diagnostics$selected_optimizer)),
              isTRUE(all.equal(saved_diagnostics$first_optimizer, checkpoint$diagnostics$first_optimizer)))
    if (fold == 1L) {
      old_checkpoint <- checkpoint
      old_checkpoint$cache_key$analysis_version <- "tts_cv_v1"
      failure <- tryCatch(runner$validate_tts_cv_checkpoint(old_checkpoint, planned, fold), error = identity)
      stopifnot(inherits(failure, "error"), grepl("cache identity", conditionMessage(failure), fixed = TRUE))
    }
  }
  invisible(NULL)
}

# Verify completion, exact reuse, cache-key invalidation and missing-table repair.
# Args: runner environment, cohort/scratch paths and a dry-run plan for the
#   fixture. Returns invisible NULL. All writes are confined to scratch paths.
test_tts_cv_runner_cache <- function(runner, cohort, scratch, planned) {
  output <- file.path(scratch, "cache_output")
  first <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L)
  check_tts_cv_saved_run(runner, first, cohort, planned)
  first_files <- file.path(first, c("metadata.rds", "predictions.csv", "complete.rds"))
  first_hashes <- tools::md5sum(first_files)
  cached <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 2L)
  stopifnot(identical(first, cached), identical(tools::md5sum(first_files), first_hashes))
  different_request <- runner$run_tts_cv(cohort, output, 11L, 8L, workers = 1L)
  different_seed <- runner$run_tts_cv(cohort, output, 12L, 9L, workers = 1L)
  rerun <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 2L, rerun = TRUE)
  stopifnot(length(unique(c(first, different_request, different_seed, rerun))) == 4L,
            identical(tools::md5sum(first_files), first_hashes))
  check_tts_cv_saved_run(runner, rerun, cohort, planned)
  request_manifest <- utils::read.csv(file.path(different_request, "fold_manifest.csv"))
  key_cols <- c("row_id", "mouse", "session", "block_ix", "fold")
  stopifnot(isTRUE(all.equal(request_manifest[key_cols], planned$manifest[key_cols], check.attributes = FALSE)))

  # Use the unique K=8 key so another valid run cannot hide the missing table.
  stopifnot(file.remove(file.path(different_request, "variance_components.csv")))
  request_plan <- planned
  request_plan$requested_k <- 8L
  repaired <- runner$run_tts_cv(cohort, output, 11L, 8L, workers = 1L)
  check_tts_cv_saved_run(runner, repaired, cohort, request_plan)
  stopifnot(file.exists(file.path(repaired, "variance_components.csv")))

  # Changing a predictor/response file must invalidate the identical configuration.
  changed <- file.path(scratch, "changed_cohort")
  stopifnot(dir.create(changed), all(file.copy(list.files(cohort, full.names = TRUE), changed)))
  block_path <- file.path(changed, "blocks.csv")
  changed_blocks <- utils::read.csv(block_path)
  changed_blocks$tts[1L] <- changed_blocks$tts[1L] + 10
  utils::write.csv(changed_blocks, block_path, row.names = FALSE)
  changed_run <- runner$run_tts_cv(changed, output, 11L, 9L, workers = 1L)
  stopifnot(!changed_run %in% c(first, different_request, different_seed, rerun, repaired),
            readRDS(file.path(changed_run, "metadata.rds"))$cache_key$input_sha256[["blocks.csv"]] !=
              readRDS(file.path(first, "metadata.rds"))$cache_key$input_sha256[["blocks.csv"]])
  invisible(NULL)
}

# Stop after the first completed fold and show resume never refits it.
# Args: runner environment, cohort/scratch directory paths, dry-run plan list.
# Returns invisible NULL. This temporary fit override exists only in the test.
test_tts_cv_runner_resume <- function(runner, cohort, scratch, planned) {
  output <- file.path(scratch, "resume_output")
  original_fit <- runner$fit_tts_cv_fold
  on.exit(runner$fit_tts_cv_fold <- original_fit)
  runner$fit_tts_cv_fold <- function(train, test, model_id, formula, fold) {
    if (fold > 1L) stop("synthetic interruption after fold one")
    original_fit(train, test, model_id, formula, fold)
  }
  failure <- tryCatch(runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L), error = identity)
  stopifnot(inherits(failure, "error"), grepl("synthetic interruption", conditionMessage(failure), fixed = TRUE))
  partial <- list.dirs(output, recursive = FALSE, full.names = TRUE)
  stopifnot(length(partial) == 1L, !file.exists(file.path(partial, "complete.rds")))
  checkpoint <- file.path(partial, "folds", "fold_001.rds")
  stopifnot(file.exists(checkpoint), !file.exists(file.path(partial, "folds", "fold_002.rds")))
  hash <- tools::md5sum(checkpoint)
  modified <- file.info(checkpoint)$mtime

  runner$fit_tts_cv_fold <- function(train, test, model_id, formula, fold) {
    if (fold == 1L) stop("resume attempted to refit an intact checkpoint")
    original_fit(train, test, model_id, formula, fold)
  }
  resumed <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L)
  stopifnot(identical(resumed, normalizePath(partial)), identical(tools::md5sum(checkpoint), hash),
            identical(file.info(checkpoint)$mtime, modified))
  check_tts_cv_saved_run(runner, resumed, cohort, planned)
  invisible(NULL)
}

# Check formula and computation-source changes invalidate an existing cache.
# Args: cohort/scratch/rcode_dir filesystem paths. Returns invisible NULL.
test_tts_cv_runner_code_cache <- function(cohort, scratch, rcode_dir) {
  mirror_root <- file.path(scratch, "source_mirror")
  stopifnot(dir.create(mirror_root), file.copy(rcode_dir, mirror_root, recursive = TRUE))
  mirror_dir <- file.path(mirror_root, basename(rcode_dir))
  runner <- source_tts_cv_runner(mirror_dir)
  output <- file.path(scratch, "mirror_output")
  first <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L)
  original_formulas <- runner$tts_cv_candidate_formulas
  runner$tts_cv_candidate_formulas <- function() {
    formulas <- original_formulas()
    formulas$M5 <- stats::as.formula("tts ~ nrew * side + I(nrew^2)", env = baseenv())
    formulas
  }
  new_formula <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L)
  cat("\n# Synthetic source checksum change.\n", file = file.path(mirror_dir, "tts_cv.R"), append = TRUE)
  runner <- source_tts_cv_runner(mirror_dir)
  new_source <- runner$run_tts_cv(cohort, output, 11L, 9L, workers = 1L)
  stopifnot(length(unique(c(first, new_formula, new_source))) == 3L)
  invisible(NULL)
}

# A relocated snapshot with the historical name must still match the approved pins.
# Args: runner environment, fixture list and scratch filesystem path.
# Returns invisible NULL. The original historical data are never touched.
test_tts_cv_runner_pins <- function(runner, fixture, scratch) {
  historical <- file.path(scratch, "sac_tts_2026-11-08_195003_cohort")
  write_tts_cv_runner_fixture(historical, fixture)
  output <- file.path(scratch, "historical_dry_output")
  failure <- tryCatch(runner$run_tts_cv(historical, output, dry_run = TRUE), error = identity)
  stopifnot(inherits(failure, "error"), grepl("SHA-256|checksum|hash|pin", conditionMessage(failure), ignore.case = TRUE),
            !file.exists(output))
  invisible(NULL)
}

# Run each end-to-end test in an owned directory under the ignored project data.
# Args: runner environment, fixture list, rcode_dir character(1). Returns invisible NULL.
test_tts_cv_runner <- function(runner, fixture, rcode_dir) {
  data_directory <- file.path(dirname(dirname(rcode_dir)), "data")
  if (!dir.exists(data_directory)) stopifnot(dir.create(data_directory))
  scratch <- tempfile("test_tts_cv_runner_", tmpdir = data_directory)
  stopifnot(dir.create(scratch))
  on.exit(unlink(scratch, recursive = TRUE))
  cohort <- write_tts_cv_runner_fixture(file.path(scratch, "cohort"), fixture)
  planned <- test_tts_cv_runner_dry_run(runner, cohort, scratch, rcode_dir)
  test_tts_cv_runner_cache(runner, cohort, scratch, planned)
  test_tts_cv_runner_resume(runner, cohort, scratch, planned)
  test_tts_cv_runner_code_cache(cohort, scratch, rcode_dir)
  test_tts_cv_runner_pins(runner, fixture, scratch)
  invisible(NULL)
}

rcode_root <- get_tts_cv_runner_test_root()
runner <- source_tts_cv_runner(rcode_root)
fixture <- make_tts_cv_runner_fixture(runner)
test_tts_cv_runner_fixture(fixture)
if (!exists("run_tts_cv", envir = runner, mode = "function", inherits = FALSE)) {
  stop("Missing TTS CV runner function: run_tts_cv", call. = FALSE)
}

test_tts_cv_runner(runner, fixture, rcode_root)
cat("All TTS CV runner tests passed.\n")
