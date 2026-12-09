# Run one session or provide the shared I/O for the criterion batch runner.
.criterion_runner_file <- NULL
for (.criterion_runner_frame in rev(sys.frames())) {
  if (!is.null(.criterion_runner_frame$ofile)) {
    .criterion_runner_file <- .criterion_runner_frame$ofile
    break
  }
}
if (is.null(.criterion_runner_file)) {
  .criterion_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.criterion_runner_file)) .criterion_runner_file <- gsub("~+~", " ", .criterion_runner_file, fixed = TRUE)
}
.criterion_runner_directory <- dirname(normalizePath(.criterion_runner_file, mustWork = TRUE))
source(file.path(.criterion_runner_directory, "run_tts_cv.R"), local = TRUE)
source(file.path(.criterion_runner_directory, "tts_criterion.R"), local = TRUE)
rm(.criterion_runner_file, .criterion_runner_frame)

# Fit/reuse one roster session and create a review directory.
# Args: cohort_dir/output_root paths, session_id character(1) full roster ID,
# dry_run/rerun logical scalars. Returns the selected plan (including all
# eligible blocks and support) for dry run, or an absolute review path.
# Original block and coefficient units follow fit_criterion_session().
run_tts_criterion <- function(cohort_dir, session_id, output_root, dry_run = FALSE, rerun = FALSE) {
  require_criterion_ids(session_id, "session_id")
  if (length(session_id) != 1L) stop("Supply exactly one full session_id.", call. = FALSE)
  run_criterion_request(cohort_dir, output_root, session_id, 1L, dry_run, rerun)
}

# Validate once, dispatch the selected roster, and publish a reviewed result.
# Args: paths and flags as above, optional character(1) session ID (NULL means
# the full roster), positive integer-valued workers or NULL. Returns dry-run
# plan or absolute review path. Concurrent workers operate on separate sessions.
run_criterion_request <- function(cohort_dir, output_root, session_id, workers, dry_run, rerun) {
  if (!is.logical(dry_run) || length(dry_run) != 1L || is.na(dry_run) ||
      !is.logical(rerun) || length(rerun) != 1L || is.na(rerun)) {
    stop("dry_run and rerun must be logical scalars.", call. = FALSE)
  }
  plan <- plan_criterion_request(cohort_dir, output_root, session_id, workers)
  if (dry_run) return(plan)
  if (!rerun) {
    cached <- find_criterion_review(plan)
    if (!is.null(cached)) return(cached)
  }
  processed_dirs <- dirname(plan$cohort$sessions$input_csv)
  if (any(!dir.exists(processed_dirs))) {
    stop("Processed session directory is missing: ", paste(unique(processed_dirs[!dir.exists(processed_dirs)]), collapse = ", "),
         call. = FALSE)
  }
  directory <- new_criterion_directory(plan$output_root)
  started <- proc.time()[["elapsed"]]
  append_tts_cv_log(directory, paste("Started criterion review with", plan$workers, "session workers"),
                    paste("Sessions", paste(plan$cohort$sessions$session, collapse = ", ")),
                    paste("Independent tuning rules: lambda.min and lambda.1se at alpha", plan$fit_key$alpha))
  tryCatch({
    snapshot_tts_cv_sources(directory, plan$fit_key$source_sha256)
    results <- collect_criterion_sessions(plan, rerun)
    tables <- criterion_review_tables(plan, results)
    history <- NULL
    if (!is.null(plan$reference)) {
      history <- compare_tts_criterion_history(tables$features, plan$reference)
      save_tts_cv_rds(history, file.path(directory, "historical_comparison.rds"))
      utils::write.csv(history$discrepancies, file.path(directory, "historical_discrepancies.csv"), row.names = FALSE)
      utils::write.csv(history$max_discrepancies, file.path(directory, "historical_max_discrepancies.csv"), row.names = FALSE)
    }
    publish_criterion_review(directory, tables, plan, history, started)
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Criterion review failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Read the frozen cohort and plan a complete request before dispatching any fit.
# Args: cohort_dir/output_root paths, optional session_id and workers as above.
# Returns named plan with selected tables, support, fit/cache identities, and
# separate historical parameter provenance. TTS and rewards remain counts.
plan_criterion_request <- function(cohort_dir, output_root, session_id, workers) {
  supplied_path <- cohort_dir
  cohort_dir <- absolute_tts_cv_path(cohort_dir, must_exist = TRUE)
  output_root <- absolute_tts_cv_path(output_root)
  historical <- "sac_tts_2026-11-08_195003_cohort" %in% basename(c(cohort_dir, path.expand(supplied_path)))
  fit_inputs <- c("blocks.csv", "audit.csv", "session_paths.csv", "cv_folds.csv")
  input_names <- c(fit_inputs, if (historical) "parameters.csv")
  input_paths <- file.path(cohort_dir, input_names)
  file_state_columns <- c("size", "mtime", "ctime")
  input_state <- file.info(input_paths)[file_state_columns]
  hashes <- tts_cv_sha256(cohort_dir, input_names)
  if (historical) verify_criterion_historical_pins(hashes)
  cohort <- read_tts_cv_cohort(cohort_dir)
  require_criterion_columns(cohort$sessions, "input_csv", "session_paths.csv")
  require_criterion_ids(cohort$sessions$input_csv, "processed source path")
  fold_columns <- c(row_id = "character", mouse = "character", session = "character", fold_id = "numeric")
  cohort$blocks <- join_criterion_saved_folds(cohort, read_tts_cv_csv(file.path(cohort_dir, "cv_folds.csv"), fold_columns))
  if (historical && (nrow(cohort$blocks) != 13552L || nrow(cohort$sessions) != 216L ||
                     length(unique(cohort$sessions$mouse)) != 9L)) {
    stop("Historical criterion cohort dimensions differ from the reviewed snapshot.", call. = FALSE)
  }
  if (nrow(cohort$sessions) == 0L) stop("Criterion cohort session roster is empty.", call. = FALSE)
  if (!is.null(session_id)) {
    if (!session_id %in% cohort$sessions$session) stop("Unknown full session_id: ", session_id, call. = FALSE)
    for (table in names(cohort)) cohort[[table]] <- cohort[[table]][cohort[[table]]$session == session_id, , drop = FALSE]
  }

  sessions <- cohort$sessions
  sessions$input_csv <- vapply(sessions$input_csv, absolute_tts_cv_path, character(1), USE.NAMES = FALSE)
  cohort$sessions <- sessions
  support <- sessions[, c("mouse", "session"), drop = FALSE]
  block_indices <- split(seq_len(nrow(cohort$blocks)), factor(cohort$blocks$session, levels = sessions$session))
  support$n_eligible <- lengths(block_indices)
  support <- add_tts_cv_session_audit(support, cohort)
  source_names <- c(tts_cv_source_names(), "tts_criterion.R", "run_tts_criterion.R", "run_tts_criterion_batch.R")
  fit_key <- list(analysis_version = "tts_criterion_v1", input_sha256 = hashes[fit_inputs],
                  source_sha256 = tts_cv_sha256(.criterion_runner_directory, source_names),
                  r_version = R.version.string, glmnet_version = as.character(utils::packageVersion("glmnet")),
                  alpha = 0.5, formulas = c("rewards_plus_side", "rewards_x_side"),
                  lambda_choices = c("lambda.min", "lambda.1se"))
  reference <- NULL
  reference_sha256 <- NULL
  if (historical) {
    reference_types <- c(mouse = "character", session = "character", model_formula = "character",
                         lambda_choice = "character", model_type = "character", alpha = "numeric")
    reference <- read_tts_cv_csv(file.path(cohort_dir, "parameters.csv"), reference_types)
    reference <- reference[reference$session %in% sessions$session, , drop = FALSE]
    reference_sha256 <- hashes[["parameters.csv"]]
  }
  if (!identical(input_state, file.info(input_paths)[file_state_columns])) {
    stop("A frozen criterion input changed during validation.", call. = FALSE)
  }
  list(cohort = cohort, cohort_dir = cohort_dir, output_root = output_root, support = support, block_indices = block_indices,
       workers = select_tts_cv_workers(nrow(sessions), workers), fit_key = fit_key, reference = reference,
       reference_sha256 = reference_sha256, review_key = list(fit_key = fit_key, sessions = support$session))
}

# Verify stage-one data pins and the two extra criterion snapshot digests.
# Args: named character(5) of observed SHA-256 values. Returns invisible NULL.
verify_criterion_historical_pins <- function(hashes) {
  verify_tts_cv_historical_pins(hashes)
  expected <- c("cv_folds.csv" = "acea4dc062af72100f350c5f96ba7f36059d93a2e30234534677beed95dec869",
                "parameters.csv" = "5daa77861c6695561333502b05fab1072179e2fb64c827f38d20a3febb89a25b")
  matches <- hashes[names(expected)] == expected
  if (!isTRUE(all(matches))) {
    stop("Historical criterion SHA-256 mismatch: ", paste(names(expected)[is.na(matches) | !matches], collapse = ", "),
         call. = FALSE)
  }
  invisible(NULL)
}

# Join the exact fold set, keeping historical block order and short-session NAs.
# Args: cohort list from read_tts_cv_cohort(), folds data.frame(n_folds, p) with
# character row_id/mouse/session and numeric fold_id. Returns the original
# blocks data.frame plus dimensionless integer fold_id, with choice units intact.
join_criterion_saved_folds <- function(cohort, folds) {
  blocks <- cohort$blocks
  for (column in c("row_id", "mouse", "session")) require_criterion_ids(folds[[column]], paste("fold", column))
  if (anyDuplicated(folds$row_id)) stop("Duplicate row_id in saved criterion folds.", call. = FALSE)
  owners <- match(folds$row_id, blocks$row_id)
  if (anyNA(owners)) stop("Saved criterion folds contain an unknown row_id.", call. = FALSE)
  if (any(folds$mouse != blocks$mouse[owners] | folds$session != blocks$session[owners])) {
    stop("Saved fold mouse or session ownership differs from the frozen blocks.", call. = FALSE)
  }
  positions <- match(blocks$session, cohort$sessions$session)
  counts <- tabulate(positions, nbins = nrow(cohort$sessions))
  needs_fold <- counts[positions] >= 5L
  if (!setequal(blocks$row_id[needs_fold], folds$row_id)) {
    stop("Saved fold keys must match all eligible blocks from sessions with at least five blocks.", call. = FALSE)
  }
  if (!is.numeric(folds$fold_id) || any(!is.finite(folds$fold_id))) {
    stop("Saved fold_id values must be finite numeric labels.", call. = FALSE)
  }
  for (session_folds in split(folds$fold_id, folds$session)) {
    labels <- sort(unique(session_folds))
    if (length(labels) < 3L || !all(labels == seq_along(labels))) {
      stop("Saved fold labels must be consecutive integers starting at one, with at least three folds per session.",
           call. = FALSE)
    }
  }
  blocks$fold_id <- as.integer(folds$fold_id[match(blocks$row_id, folds$row_id)])
  blocks
}

# Allocate a timestamped criterion directory without overwriting prior runs.
# Args: parent absolute output path. Returns absolute path to the new directory.
new_criterion_directory <- function(parent) {
  if (!dir.exists(parent)) dir.create(parent, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(parent)) stop("Could not create criterion output root: ", parent, call. = FALSE)
  timestamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  base <- file.path(parent, paste0("tts_criterion_", timestamp))
  directory <- base
  suffix <- 1L
  repeat {
    if (dir.create(directory, showWarnings = FALSE)) return(normalizePath(directory, winslash = "/", mustWork = TRUE))
    if (!file.exists(directory)) stop("Could not create criterion directory: ", directory, call. = FALSE)
    directory <- paste0(base, "_", suffix)
    suffix <- suffix + 1L
  }
}

# Return prior timestamped criterion directories from most recently created.
# Args: parent filesystem path. Returns character paths, possibly empty.
criterion_saved_directories <- function(parent) {
  if (!dir.exists(parent)) return(character())
  paths <- list.dirs(parent, recursive = FALSE, full.names = TRUE)
  paths <- paths[grepl("^tts_criterion_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}(_[0-9]+)?$", basename(paths))]
  suffix <- ifelse(grepl("_[0-9]+$", sub("^tts_criterion_.{17}", "", basename(paths))),
                   as.integer(sub("^.*_", "", basename(paths))), 0L)
  paths[order(substr(basename(paths), 1L, 31L), suffix, decreasing = TRUE)]
}

# Fit or reuse each session with one requested numerical thread per worker.
# Args: plan from plan_criterion_request(), rerun logical(1). Returns character
# result.rds paths aligned to the selected roster. No frozen inputs are reread.
collect_criterion_sessions <- function(plan, rerun) {
  thread_vars <- c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS")
  previous <- Sys.getenv(thread_vars, unset = NA_character_)
  do.call(Sys.setenv, as.list(stats::setNames(rep("1", length(thread_vars)), thread_vars)))
  on.exit({
    if (any(!is.na(previous))) do.call(Sys.setenv, as.list(previous[!is.na(previous)]))
    if (anyNA(previous)) Sys.unsetenv(names(previous)[is.na(previous)])
  })
  indices <- seq_len(nrow(plan$cohort$sessions))
  if (plan$workers == 1L) {
    results <- lapply(indices, persist_criterion_session, plan = plan, rerun = rerun)
  } else {
    results <- parallel::mclapply(indices, persist_criterion_session, plan = plan, rerun = rerun,
                                   mc.cores = plan$workers, mc.set.seed = FALSE, mc.preschedule = FALSE)
  }
  for (index in indices) {
    if (!is.character(results[[index]]) || length(results[[index]]) != 1L || inherits(results[[index]], "try-error")) {
      detail <- if (is.null(results[[index]])) "Worker returned no result." else as.character(results[[index]])
      stop("Criterion session ", plan$cohort$sessions$session[index], " failed: ", detail, call. = FALSE)
    }
  }
  unlist(results, use.names = FALSE)
}

# Save/reuse a versioned one-session result beside the processed source path.
# Args: index integer row into the plan's roster, plan and rerun flag as above.
# Returns absolute result.rds path. Includes all eligible original-order rows
# and the model features and predictions in original choice/reward units.
persist_criterion_session <- function(index, plan, rerun) {
  session <- plan$cohort$sessions[index, , drop = FALSE]
  key <- session[, c("mouse", "session"), drop = FALSE]
  blocks <- plan$cohort$blocks[plan$block_indices[[index]], , drop = FALSE]
  cache_key <- c(plan$fit_key, list(mouse = key$mouse, session = key$session))
  parent <- file.path(dirname(session$input_csv), "tts_criterion")
  if (!rerun) {
    for (directory in criterion_saved_directories(parent)) {
      path <- file.path(directory, "result.rds")
      if (!file.exists(path)) next
      saved <- tryCatch(readRDS(path), error = function(failure) NULL)
      if (valid_saved_criterion_session(saved, key, blocks, cache_key)) return(path)
    }
  }
  started <- proc.time()[["elapsed"]]
  result <- fit_criterion_session(key, blocks)
  result$blocks <- blocks
  result$meta <- list(generator = "fit_criterion_session", cache_key = cache_key,
                      units = c(tts = "choices", nrew = "previous rewarded trials",
                                slope = "choices per previous rewarded trial", residual_sd = "choices"),
                      elapsed_seconds = proc.time()[["elapsed"]] - started, fitted_at = Sys.time())
  if (!valid_saved_criterion_session(result, key, blocks, cache_key)) {
    stop("Criterion fit returned malformed session or block keys for ", key$session, call. = FALSE)
  }
  directory <- new_criterion_directory(parent)
  path <- file.path(directory, "result.rds")
  save_tts_cv_rds(result, path)
  path
}

# Validate cached session identity, full feature keys, and prediction block order.
# Args: saved session result list, key one roster row, blocks original eligible
# rows, and exact session cache_key. Returns logical(1). All keys are unitless.
valid_saved_criterion_session <- function(saved, key, blocks, cache_key) {
  if (!is.list(saved) || !is.list(saved$meta) || !identical(saved$meta$cache_key, cache_key) ||
      !identical(saved$blocks, blocks) || !is.data.frame(saved$features) || !is.data.frame(saved$predictions)) return(FALSE)
  features <- saved$features
  predictions <- saved$predictions
  group_keys <- c("model_formula", "lambda_choice")
  if (nrow(features) != 4L || !all(c("mouse", "session", "status", group_keys) %in% names(features)) ||
      !all(c("row_id", "mouse", "session", group_keys) %in% names(predictions)) ||
      !all(features$mouse %in% key$mouse) || !all(features$session %in% key$session) ||
      !all(predictions$mouse %in% key$mouse) || !all(predictions$session %in% key$session) ||
      !setequal(features$model_formula, cache_key$formulas) || !setequal(features$lambda_choice, cache_key$lambda_choices) ||
      anyDuplicated(features[, group_keys, drop = FALSE])) return(FALSE)
  successful <- which(features$status == "ok")
  if (nrow(predictions) != length(successful) * nrow(blocks)) return(FALSE)
  for (row in successful) {
    selected <- predictions$model_formula %in% features$model_formula[row] &
      predictions$lambda_choice %in% features$lambda_choice[row]
    if (!identical(predictions$row_id[selected], blocks$row_id)) return(FALSE)
  }
  TRUE
}

# Collect saved features, matched pairs, audit support, and numerical pointers.
# Args: plan and result.rds paths aligned to its roster. Returns named review
# tables; features retain coefficient/TTS units and pairs are signed differences.
criterion_review_tables <- function(plan, results) {
  features <- do.call(rbind, lapply(lapply(results, readRDS), `[[`, "features"))
  paired <- pair_criterion_features(features)
  index <- plan$support[, c("mouse", "session"), drop = FALSE]
  index$result_path <- results
  list(features = features, paired_features = paired, session_support = plan$support, session_results = index)
}

# Return required review files relative to a run path, in checksum order.
# Args: plan from plan_criterion_request(). Returns character file paths.
criterion_review_files <- function(plan) {
  c("features.csv", "paired_features.csv", "session_support.csv", "session_results.csv", "metadata.rds", "run.log",
    "SUMMARY.md", file.path("scripts", names(plan$fit_key$source_sha256)),
    if (!is.null(plan$reference)) c("historical_comparison.rds", "historical_discrepancies.csv", "historical_max_discrepancies.csv"))
}

# Find a complete review whose outputs and per-session result bytes still match.
# Args: plan from plan_criterion_request(). Returns absolute path or NULL.
find_criterion_review <- function(plan) {
  for (directory in criterion_saved_directories(plan$output_root)) {
    marker_path <- file.path(directory, "complete.rds")
    if (!file.exists(marker_path)) next
    valid <- tryCatch({
      marker <- readRDS(marker_path)
      identical(marker$cache_key, plan$review_key) && identical(marker$reference_sha256, plan$reference_sha256) &&
        identical(marker$output_sha256, tts_cv_sha256(directory, criterion_review_files(plan))) &&
        identical(marker$result_md5, tools::md5sum(names(marker$result_md5)))
    }, error = function(failure) FALSE)
    if (isTRUE(valid)) return(normalizePath(directory, winslash = "/", mustWork = TRUE))
  }
  NULL
}

# Write review tables and provenance, then publish acceptance only after checks.
# Args: directory absolute path, tables from criterion_review_tables(), plan,
# optional history comparison list, started process elapsed seconds at launch.
# Returns invisible NULL. A historical failure remains on disk for inspection.
publish_criterion_review <- function(directory, tables, plan, history, started) {
  for (name in names(tables)) {
    path <- file.path(directory, paste0(name, ".csv"))
    utils::write.csv(tables[[name]], path, row.names = FALSE)
    check <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (!identical(names(check), names(tables[[name]])) || nrow(check) != nrow(tables[[name]])) {
      stop("Saved criterion table failed validation: ", name, call. = FALSE)
    }
  }
  elapsed <- proc.time()[["elapsed"]] - started
  metadata <- list(generator = "run_tts_criterion", cache_key = plan$review_key,
                   cohort_dir = plan$cohort_dir, reference_sha256 = plan$reference_sha256,
                   historical_agreement = if (!is.null(history)) history$passed,
                   workers = plan$workers, elapsed_seconds = elapsed,
                   validated_at = Sys.time(), units = c(tts = "choices", nrew = "previous rewarded trials",
                                                         slope = "choices per previous rewarded trial", residual_sd = "choices"))
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  features <- tables$features
  attention <- features[features$status != "ok" | nzchar(features$warnings), , drop = FALSE]
  if (nrow(attention)) {
    append_tts_cv_log(directory, paste(attention$session, attention$model_formula, attention$lambda_choice,
                                       attention$status, attention$reason, attention$warnings))
  }
  append_tts_cv_log(directory, sprintf("Validated review tables after %.2f seconds", elapsed))
  write_criterion_summary(directory, tables, history, elapsed)
  if (!is.null(history) && !isTRUE(history$passed)) {
    stop("Historical interaction estimates failed acceptance. See historical_discrepancies.csv in ", directory,
         call. = FALSE)
  }
  output_hashes <- tts_cv_sha256(directory, criterion_review_files(plan))
  result_hashes <- tools::md5sum(tables$session_results$result_path)
  if (anyNA(result_hashes)) stop("A session result could not be verified.", call. = FALSE)
  save_tts_cv_rds(list(cache_key = plan$review_key, reference_sha256 = plan$reference_sha256,
                       output_sha256 = output_hashes, result_md5 = result_hashes), file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Write a short scientific summary for the reviewed session(s).
# Args: directory path, named review tables, history result or NULL, elapsed
# numeric(1) seconds. Returns invisible NULL after writing SUMMARY.md.
write_criterion_summary <- function(directory, tables, history, elapsed) {
  features <- tables$features
  available <- sum(features$status == "ok")
  pairs <- sum(!is.na(tables$paired_features$delta_average_reward_slope))
  text <- c("# TTS session criterion review", "",
            "Compare additive and side-interaction elastic nets tuned separately with each session's saved folds.", "",
            sprintf("The frozen snapshot contributed %d eligible blocks across %d sessions.",
                    sum(tables$session_support$n_eligible), nrow(tables$session_support)),
            sprintf("There were %d available fits out of %d formula-and-penalty rows and %d complete pairs out of %d.",
                    available, nrow(features), pairs, nrow(tables$paired_features)),
            "Reward sensitivity is the equal-side average signed slope in choices per preceding rewarded trial.",
            "The intercept is measured in choices at zero prior rewards. Residual spread is the sample SD of in-sample residuals in choices.",
            sprintf("The review took %.2f seconds. Computation sources are recorded in `scripts/`.", elapsed),
            "", "## Sessions", "", paste0("- ", tables$session_results$session))
  if (!is.null(history)) {
    text <- c(text, "", "## Historical agreement", "",
              if (history$passed) "Both interaction penalty rules agree with the pinned historical estimates."
              else "Historical estimate checks found discrepancies. See `historical_discrepancies.csv` for the affected keys.")
  }
  writeLines(text, file.path(directory, "SUMMARY.md"))
  invisible(NULL)
}

# Compare interaction features to the pinned historical estimates by exact key.
# Args: features data.frame from fit_criterion_session(), reference historical
# parameters data.frame (one selected roster, with legacy numeric/None values).
# Returns list(passed, discrepancies, max_discrepancies); each numeric difference
# uses its field's original units and the historical absolute/relative tolerance.
compare_tts_criterion_history <- function(features, reference) {
  keys <- c("mouse", "session", "model_formula", "lambda_choice")
  estimates <- c("lambda_value", "coefficient_intercept", "coefficient_prev_n_rewarded", "coefficient_block_side_left",
                 "coefficient_prev_n_rewarded_block_side_left", "right_intercept", "left_intercept", "average_intercept",
                 "right_reward_slope", "left_reward_slope", "average_reward_slope", "residual_sd")
  require_criterion_columns(features, c(keys, "n_valid_blocks", estimates, "status", "slope_pass"), "current features")
  require_criterion_columns(reference, c(keys, "n_valid_blocks", estimates, "model_type", "alpha"), "historical parameters")
  comparison_formula <- "rewards_x_side"
  current <- features[features$model_formula %in% comparison_formula, , drop = FALSE]
  historical_alpha <- criterion_history_numbers(reference$alpha)$values
  historical <- reference[reference$model_formula %in% comparison_formula & reference$model_type %in% "elastic_net" &
                            historical_alpha %in% 0.5, , drop = FALSE]
  current_keys <- current[, keys, drop = FALSE]
  historical_keys <- historical[, keys, drop = FALSE]
  for (column in keys) {
    require_criterion_ids(current_keys[[column]], paste("current", column))
    require_criterion_ids(historical_keys[[column]], paste("historical", column))
  }
  duplicate_current <- duplicated(current_keys) | duplicated(current_keys, fromLast = TRUE)
  duplicate_history <- duplicated(historical_keys) | duplicated(historical_keys, fromLast = TRUE)
  if (any(duplicate_current) || any(duplicate_history)) {
    duplicates <- rbind(current_keys[duplicate_current, , drop = FALSE], historical_keys[duplicate_history, , drop = FALSE])
    return(list(passed = FALSE, discrepancies = criterion_history_rows(unique(duplicates), "key", "Duplicate key", NA, NA_real_),
                max_discrepancies = data.frame(field = character(), max_abs_diff = numeric())))
  }
  current_keys$current_row <- seq_len(nrow(current))
  historical_keys$historical_row <- seq_len(nrow(historical))
  joined <- merge(current_keys, historical_keys, by = keys, all = TRUE, sort = FALSE)
  missing <- is.na(joined$current_row) | is.na(joined$historical_row)
  missing_keys <- joined[missing, keys, drop = FALSE]
  discrepancies <- list(criterion_history_rows(missing_keys, "key", ifelse(is.na(joined$current_row[missing]), NA, "Present"),
                                                ifelse(is.na(joined$historical_row[missing]), NA, "Present"), NA_real_))
  current <- current[joined$current_row[!missing], , drop = FALSE]
  historical <- historical[joined$historical_row[!missing], , drop = FALSE]
  matched_keys <- current[, keys, drop = FALSE]

  fields <- c("n_valid_blocks", estimates)
  maxima <- data.frame(field = fields, max_abs_diff = rep(NA_real_, length(fields)))
  for (index in seq_along(fields)) {
    field <- fields[index]
    current_numbers <- criterion_history_numbers(current[[field]])
    historical_numbers <- criterion_history_numbers(historical[[field]])
    values <- current_numbers$values
    expected <- historical_numbers$values
    absolute_difference <- abs(values - expected)
    compared <- !is.na(absolute_difference)
    if (any(compared)) maxima$max_abs_diff[index] <- max(absolute_difference[compared])
    tolerance <- if (field == "n_valid_blocks") 0 else 1e-8 + 1e-7 * abs(expected)
    different <- current_numbers$invalid | historical_numbers$invalid | xor(is.na(values), is.na(expected)) |
      (compared & absolute_difference > tolerance)
    discrepancies[[length(discrepancies) + 1L]] <- criterion_history_rows(
      matched_keys[different, , drop = FALSE], field, current[[field]][different], historical[[field]][different],
      absolute_difference[different]
    )
  }
  historical_slope <- criterion_history_numbers(historical$average_reward_slope)$values
  expected_pass <- abs(historical_slope) < 0.5
  pass <- current$slope_pass
  changed_pass <- xor(is.na(pass), is.na(expected_pass)) | (!is.na(pass) & !is.na(expected_pass) & pass != expected_pass)
  discrepancies[[length(discrepancies) + 1L]] <- criterion_history_rows(
    matched_keys[changed_pass, , drop = FALSE], "slope_pass", pass[changed_pass], expected_pass[changed_pass], NA_real_
  )
  available <- current$status %in% "ok"
  expected_available <- !is.na(historical_slope)
  changed_availability <- available != expected_available
  discrepancies[[length(discrepancies) + 1L]] <- criterion_history_rows(
    matched_keys[changed_availability, , drop = FALSE], "status", current$status[changed_availability],
    ifelse(expected_available[changed_availability], "ok", "unavailable"), NA_real_
  )
  rows <- do.call(rbind, discrepancies)
  rownames(rows) <- NULL
  list(passed = nrow(joined) > 0L && nrow(rows) == 0L, discrepancies = rows, max_discrepancies = maxima)
}

# Convert historical numeric strings and the legacy missing marker safely.
# Args: values vector numeric or character in one field's original units.
# Returns list(values numeric, invalid logical), both aligned to input rows.
criterion_history_numbers <- function(values) {
  if (is.numeric(values)) {
    parsed <- as.numeric(values)
    missing <- is.na(values)
  } else {
    values <- as.character(values)
    missing <- is.na(values) | trimws(values) %in% c("None", "NA", "")
    parsed <- suppressWarnings(as.numeric(values))
  }
  invalid <- !missing & !is.finite(parsed)
  parsed[missing | invalid] <- NA_real_
  list(values = parsed, invalid = invalid)
}

# Create keyed comparison failures in a consistent export schema.
# Args: keys data.frame(n,4), field character(1), current/reference values and
# difference numeric in the field's original units (NA if unavailable).
# Value vectors may be scalar or length n. Returns data.frame(n,p).
criterion_history_rows <- function(keys, field, current, reference, difference) {
  count <- nrow(keys)
  cbind(keys, data.frame(field = rep(field, count), current_value = rep(as.character(current), length.out = count),
                         reference_value = rep(as.character(reference), length.out = count),
                         abs_diff = rep(difference, length.out = count)))
}

# Parse the documented single-session or batch command-line options.
# Args: arguments character vector, batch logical(1). Returns named options.
parse_criterion_options <- function(arguments, batch) {
  flags <- c("--dry-run", "--rerun")
  value_options <- c("--cohort-dir", "--output-root", if (batch) "--workers" else "--session-id")
  options <- list(dry_run = FALSE, rerun = FALSE)
  index <- 1L
  while (index <= length(arguments)) {
    argument <- arguments[index]
    if (!argument %in% c(flags, value_options)) stop("Unknown criterion option: ", argument, call. = FALSE)
    name <- gsub("-", "_", substring(argument, 3L))
    if (argument %in% flags) {
      options[[name]] <- TRUE
    } else {
      index <- index + 1L
      if (index > length(arguments) || startsWith(arguments[index], "--")) {
        stop("Missing value for ", argument, call. = FALSE)
      }
      options[[name]] <- arguments[index]
    }
    index <- index + 1L
  }
  if (is.null(options$cohort_dir) || is.null(options$output_root) || (!batch && is.null(options$session_id))) {
    stop("Supply --cohort-dir and --output-root", if (!batch) " and a full --session-id", ".", call. = FALSE)
  }
  options
}

# Print a run path or compact dry-run summary. Args: criterion result path or
# plan list. Returns that value invisibly; all displayed counts are unitless.
print_criterion_run <- function(result) {
  if (is.list(result)) {
    cat(sprintf("TTS criterion dry run: %d sessions, %d eligible blocks, %d workers\n",
                nrow(result$support), sum(result$support$n_eligible), result$workers))
    if (nrow(result$support) == 1L) print(result$support, row.names = FALSE)
  } else cat(result, "\n", sep = "")
  invisible(result)
}

# Single-session CLI. Input: commandArgs(TRUE). Returns a plan/path invisibly.
main_tts_criterion <- function() {
  options <- parse_criterion_options(commandArgs(TRUE), batch = FALSE)
  result <- run_tts_criterion(options$cohort_dir, options$session_id, options$output_root,
                             dry_run = options$dry_run, rerun = options$rerun)
  print_criterion_run(result)
}

if (sys.nframe() == 0L) main_tts_criterion()
