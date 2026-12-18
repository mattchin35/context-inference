# Run known-session TTS cross-validation on a frozen cohort.
.tts_cv_runner_file <- NULL
for (.tts_cv_runner_frame in rev(sys.frames())) {
  if (!is.null(.tts_cv_runner_frame$ofile)) {
    .tts_cv_runner_file <- .tts_cv_runner_frame$ofile
    break
  }
}
if (is.null(.tts_cv_runner_file)) {
  .tts_cv_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  # Rscript escapes spaces in the --file entry when launched by absolute path.
  if (!file.exists(.tts_cv_runner_file)) .tts_cv_runner_file <- gsub("~+~", " ", .tts_cv_runner_file, fixed = TRUE)
}
.tts_cv_runner_directory <- dirname(normalizePath(.tts_cv_runner_file, mustWork = TRUE))
source(file.path(.tts_cv_runner_directory, "tts_cv.R"), local = TRUE)
rm(.tts_cv_runner_file, .tts_cv_runner_frame)

# Run or resume known-session TTS prediction, or plan the run without writes.
#
# Args:
#   cohort_dir, output_root: character scalars giving the frozen cohort directory
#     and the parent of new timestamped analysis directories.
#   seed, requested_k: nonnegative seed and positive requested fold count,
#     integer-valued scalars. The owned roster determines the feasible K.
#   workers: positive integer-valued scalar, or NULL to choose from the feasible
#     K, available cores and memory. Parallel workers fit separate folds.
#   dry_run, rerun: logical scalars. Dry run returns an in-memory plan; rerun
#     creates a fresh directory even when the cache identity already exists.
# Returns:
#   Dry run returns a list with cohort tables, block manifest, fit plan, session
#   and training support, feasibility and exact cache identity. A real run
#   returns the absolute output directory after publishing all results. TTS and
#   RMSE use choices, nrew uses previous rewarded trials, and MSE uses choices^2.
run_tts_cv <- function(cohort_dir, output_root, seed = 0L, requested_k = 10L,
                       workers = NULL, dry_run = FALSE, rerun = FALSE) {
  if (!is.logical(dry_run) || length(dry_run) != 1L || is.na(dry_run) ||
      !is.logical(rerun) || length(rerun) != 1L || is.na(rerun)) {
    stop("dry_run and rerun must be single logical values.", call. = FALSE)
  }
  plan <- plan_tts_cv_run(cohort_dir, output_root, seed, requested_k, workers)
  if (dry_run) return(plan)
  if (!plan$feasible) {
    limiting <- plan$support$session[plan$support$limiting]
    stop("TTS CV requires at least two folds for every roster session. Limiting sessions: ",
         paste(limiting, collapse = ", "), call. = FALSE)
  }
  cached <- if (rerun) NULL else find_tts_cv_run(plan$output_root, plan$cache_key)
  if (!is.null(cached) && cached$complete) return(cached$directory)
  directory <- if (is.null(cached)) create_tts_cv_run_directory(plan$output_root) else cached$directory
  complete_path <- file.path(directory, "complete.rds")
  if (file.exists(complete_path) && !file.remove(complete_path)) {
    stop("Could not clear the invalid completion marker in ", directory, call. = FALSE)
  }
  metadata_path <- file.path(directory, "metadata.rds")
  metadata <- if (is.null(cached)) {
    list(generator = "run_tts_cv", cache_key = plan$cache_key, cohort_dir = plan$cohort_dir,
         started_at = Sys.time(), units = c(tts = "choices", nrew = "previous rewarded trials",
                                            mse = "choices squared", rmse = "choices"),
         historical_source_drift = plan$historical_source_drift)
  } else readRDS(metadata_path)
  started <- proc.time()[["elapsed"]]
  append_tts_cv_log(directory, paste(if (is.null(cached)) "Started" else "Resumed", "TTS CV"),
                    sprintf("Seed %d, requested K %d, used K %d, workers %d",
                            plan$cache_key$seed, plan$requested_k, plan$used_k, plan$workers),
                    paste("Sessions", paste(plan$support$session, collapse = ", ")))
  tryCatch({
    save_tts_cv_rds(metadata, metadata_path)
    snapshot_tts_cv_sources(directory, plan$cache_key$source_sha256)
    folds <- run_tts_cv_folds(plan, directory)
    full <- run_tts_cv_full_refits(plan, directory)
    tables <- tts_cv_output_tables(plan, folds, full)
    metadata$workers <- plan$workers
    publish_tts_cv_results(tables, plan, metadata, directory, started)
  }, error = function(failure) {
    append_tts_cv_log(directory, sprintf("Run interrupted or failed after %.2f seconds: %s",
                                        proc.time()[["elapsed"]] - started, conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Build the frozen-input identity, fold map and work plan without disk writes.
# Args: filesystem paths, integer-valued seed/K/workers as in run_tts_cv().
# Returns: the named dry-run result of run_tts_cv(), in original TTS units.
plan_tts_cv_run <- function(cohort_dir, output_root, seed, requested_k, workers) {
  supplied_cohort_dir <- cohort_dir
  cohort_dir <- absolute_tts_cv_path(cohort_dir, must_exist = TRUE)
  output_root <- absolute_tts_cv_path(output_root)
  input_names <- c("blocks.csv", "audit.csv", "session_paths.csv")
  input_hashes <- tts_cv_sha256(cohort_dir, input_names)
  historical <- "sac_tts_2026-11-08_195003_cohort" %in% basename(c(cohort_dir, path.expand(supplied_cohort_dir)))
  if (historical) verify_tts_cv_historical_pins(input_hashes)
  cohort <- read_tts_cv_cohort(cohort_dir)
  if (!identical(input_hashes, tts_cv_sha256(cohort_dir, input_names))) {
    stop("Cohort input hashes changed while reading the snapshot.", call. = FALSE)
  }
  split <- assign_tts_cv_folds(cohort$blocks, cohort$sessions, requested_k, seed)
  formulas <- tts_cv_candidate_formulas()
  formula_text <- vapply(formulas, tts_cv_formula_text, character(1))
  source_hashes <- tts_cv_sha256(.tts_cv_runner_directory, tts_cv_source_names())
  package_names <- c("lme4", "Matrix", "nloptr", "minqa", "reformulas")
  package_versions <- stats::setNames(character(length(package_names)), package_names)
  for (package in package_names) {
    package_versions[package] <- tryCatch(as.character(utils::packageVersion(package)),
                                          error = function(failure) "not installed")
  }
  cache_key <- list(analysis_version = "tts_cv_v2", input_sha256 = input_hashes, source_sha256 = source_hashes,
                    formulas = formula_text, r_version = R.version.string, package_versions = package_versions,
                    optimizer_settings = tts_cv_optimizer_settings(),
                    seed = as.integer(seed), requested_k = split$requested_k, used_k = split$used_k,
                    manifest = split$manifest)
  folds <- if (split$feasible) seq_len(split$used_k) else integer()
  fit_plan <- data.frame(fold = rep(c(folds, if (split$feasible) NA_integer_), each = length(formulas)))
  fit_plan$fit_scope <- rep("fold", nrow(fit_plan))
  fit_plan$fit_scope[is.na(fit_plan$fold)] <- "full_data"
  fit_plan$model_id <- rep(names(formulas), times = length(folds) + as.integer(split$feasible))
  fit_plan$formula <- unname(formula_text[fit_plan$model_id])
  split$support <- add_tts_cv_session_audit(split$support, cohort)
  c(split, list(cohort = cohort, cohort_dir = cohort_dir, output_root = output_root, formulas = formulas,
                fit_plan = fit_plan, cache_key = cache_key,
                historical_source_drift = if (historical) tts_cv_historical_drift(),
                workers = select_tts_cv_workers(length(folds), workers)))
}

# Record original coverage, eligibility and last audited index per roster session.
# Args: support data.frame(n_sessions, p), cohort list from read_tts_cv_cohort().
# Returns: augmented session table. Counts and original indices are unitless.
add_tts_cv_session_audit <- function(support, cohort) {
  audit_rows <- split(seq_len(nrow(cohort$audit)), factor(cohort$audit$session, levels = support$session))
  eligible_sessions <- match(cohort$blocks$session[cohort$blocks$tts == 0], support$session)
  support$n_original <- lengths(audit_rows)
  support$n_excluded <- support$n_original - support$n_eligible
  support$n_invalid_tts <- integer(nrow(support))
  support$n_immediate_correct <- tabulate(eligible_sessions, nbins = nrow(support))
  support$last_block_ix <- rep(NA_real_, nrow(support))
  support$truncation <- rep("unknown", nrow(support))
  support$task_contingencies <- rep("unknown", nrow(support))
  for (index in seq_along(audit_rows)) {
    rows <- audit_rows[[index]]
    if (length(rows)) support$last_block_ix[index] <- max(cohort$audit$block_ix[rows])
    support$n_invalid_tts[index] <- sum(grepl("(^|;)invalid_tts(;|$)", cohort$audit$exclusion_reason[rows]))
  }
  support
}

# Resolve a scalar filesystem path without creating it. Args: path character(1),
# must_exist logical(1). Returns an absolute character(1) filesystem path.
absolute_tts_cv_path <- function(path, must_exist = FALSE) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop("Expected one filesystem path.", call. = FALSE)
  }
  path <- path.expand(path)
  if (!startsWith(path, "/") && !grepl("^[A-Za-z]:[/\\\\]", path)) path <- file.path(getwd(), path)
  normalizePath(path, winslash = "/", mustWork = must_exist)
}

# Return a stable one-line character representation of an R model formula.
# Args: formula R formula using prepared block fields. Returns character(1).
tts_cv_formula_text <- function(formula) paste(deparse(formula, width.cutoff = 500L), collapse = " ")

# Return relative computation-source paths in the Rcode directory. Input: none.
# Output: character paths, including data and preprocessing sources used by CV.
tts_cv_source_names <- function() {
  c("run_tts_cv.R", "tts_cv.R", "tts_modeling.R", "tts_data.R", "block_residual_modeling.R", "source_utils.R",
    "preprocessing/block_preprocessing.R", "preprocessing/common_preprocessing.R", "Rcode.Rproj")
}

# Hash a stable list of files through sha256sum without resplitting path arguments.
# Args: directory character(1), names relative character paths. Returns a named
# character vector of lowercase SHA-256 digests aligned to names.
tts_cv_sha256 <- function(directory, names) {
  paths <- file.path(directory, names)
  if (!all(file.exists(paths) & !dir.exists(paths))) {
    stop("Missing files for SHA-256: ", paste(paths[!file.exists(paths) | dir.exists(paths)], collapse = ", "),
         call. = FALSE)
  }
  if (!nzchar(Sys.which("sha256sum"))) stop("TTS CV requires the sha256sum command.", call. = FALSE)
  output <- suppressWarnings(system2("sha256sum", c("--", shQuote(paths)), stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  output <- sub("^\\\\", "", output)
  if (!is.null(status) || length(output) != length(paths) ||
      !all(grepl("^[0-9a-f]{64} ", output))) {
    stop("Could not compute SHA-256 for ", directory, call. = FALSE)
  }
  stats::setNames(substr(output, 1L, 64L), names)
}

# Check the approved SHA-256 pins for the named historical snapshot.
# Args: observed named character(3) of input digests. Returns invisible NULL,
# or an error naming any changed frozen file before splitting or resuming.
verify_tts_cv_historical_pins <- function(observed) {
  expected <- c("blocks.csv" = "0c39a1b87523e9e4be14cf4025abc39f0fadd108f4e7de851ed81b7809f979d0",
                "audit.csv" = "4c111e1de7256c4230872669d284cb60bc94c86a6b5626fadaf1fe298e3a8cc5",
                "session_paths.csv" = "b7e535c6b41a05389cf588763bd6451ecf11caa5640ffda7e2929ac77f79d487")
  matches <- observed[names(expected)] == expected
  if (!isTRUE(all(matches))) {
    stop("Historical TTS cohort SHA-256 mismatch: ", paste(names(expected)[is.na(matches) | !matches], collapse = ", "),
         call. = FALSE)
  }
  invisible(NULL)
}

# Return the documented 2026-12-09 provenance check for the historical cohort.
# Input: none. Output: named list of date, unitless counts and a scientific note.
tts_cv_historical_drift <- function() {
  list(checked_on = "2026-12-09", source_hashes_changed = 216L, session_audits_changed = 5L,
       newly_eligible = 2L, removed = 0L, shared_blocks_reproduced = 13552L,
       note = paste("All 216 current source hashes differed from the frozen hashes, and five session audits changed.",
                    "Re-preparation added one eligible block each for CT016 on May 14 and May 22 and removed zero.",
                    "TTS, previous rewards and side matched on all 13,552 shared rows."))
}

# Bound concurrent fold workers by K and cores, with a default memory budget.
# Args: fold_count integer(1), requested positive integer-valued scalar or NULL.
# Returns integer(1), zero for an infeasible split. On Linux the default keeps
# 6 GiB free and budgets 6 GiB per worker. Explicit workers override that estimate.
select_tts_cv_workers <- function(fold_count, requested) {
  if (!is.null(requested) && (!is.numeric(requested) || length(requested) != 1L ||
      !is.finite(requested) || requested < 1 || requested > .Machine$integer.max || requested != floor(requested))) {
    stop("workers must be a positive integer scalar.", call. = FALSE)
  }
  if (fold_count == 0L) return(0L)
  if (.Platform$OS.type == "windows") return(1L)
  cores <- parallel::detectCores()
  if (nzchar(Sys.which("nproc"))) {
    detected <- suppressWarnings(as.integer(system2("nproc", stdout = TRUE)))
    if (length(detected) == 1L && !is.na(detected) && detected > 0L) cores <- detected
  }
  if (is.na(cores) || cores < 1L) cores <- 1L
  if (is.null(requested)) {
    requested <- 1L
    if (file.exists("/proc/meminfo")) {
      line <- grep("^MemAvailable:", readLines("/proc/meminfo", warn = FALSE), value = TRUE)
      kib <- as.numeric(sub("^MemAvailable:[[:space:]]*([0-9]+).*$", "\\1", line))
      if (length(kib) == 1L && is.finite(kib)) requested <- max(1L, floor((kib / 1024^2 - 6) / 6))
    }
  }
  as.integer(min(fold_count, cores, requested))
}

# Allocate a unique, sortable run directory in the existing timezone convention.
# Args: output_root absolute filesystem path. Returns an absolute new path.
create_tts_cv_run_directory <- function(output_root) {
  if (!dir.exists(output_root) && !dir.create(output_root, recursive = TRUE)) {
    stop("Could not create TTS CV output root: ", output_root, call. = FALSE)
  }
  stamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  stem <- file.path(output_root, paste0("tts_cv_", stamp))
  directory <- stem
  suffix <- 1L
  repeat {
    if (dir.create(directory, showWarnings = FALSE)) return(normalizePath(directory, mustWork = TRUE))
    if (!file.exists(directory)) stop("Could not create TTS CV run directory: ", directory, call. = FALSE)
    directory <- paste0(stem, "_", suffix)
    suffix <- suffix + 1L
  }
}

# Return the newest matching complete run, or the newest exact partial match.
# Args: output_root absolute path and cache_key named list from plan_tts_cv_run().
# Returns NULL or list(directory=character(1), complete=logical(1)).
find_tts_cv_run <- function(output_root, cache_key) {
  if (!dir.exists(output_root)) return(NULL)
  directories <- list.dirs(output_root, full.names = TRUE, recursive = FALSE)
  directories <- directories[startsWith(basename(directories), "tts_cv_")]
  directories <- normalizePath(directories, winslash = "/", mustWork = TRUE)
  directories <- directories[order(file.info(directories)$mtime, decreasing = TRUE)]
  partial <- NULL
  partial_started <- -Inf
  for (directory in directories) {
    metadata_path <- file.path(directory, "metadata.rds")
    if (!file.exists(metadata_path)) next
    metadata <- tryCatch(readRDS(metadata_path), error = function(failure) NULL)
    if (!is.list(metadata) || !identical(metadata$cache_key, cache_key)) next
    if (tts_cv_result_is_complete(directory, cache_key)) return(list(directory = directory, complete = TRUE))
    started_at <- as.numeric(metadata$started_at)
    if (is.null(partial) || isTRUE(started_at > partial_started)) {
      partial <- list(directory = directory, complete = FALSE)
      partial_started <- started_at
    }
  }
  partial
}

# Persist an R object with an atomic rename on the destination filesystem.
# Args: object any R object, path character(1) destination path. Returns NULL.
save_tts_cv_rds <- function(object, path) {
  temporary <- tempfile(paste0(".", basename(path), "_"), tmpdir = dirname(path))
  on.exit(unlink(temporary))
  saveRDS(object, temporary)
  if (!file.rename(temporary, path)) stop("Could not publish ", path, call. = FALSE)
  invisible(NULL)
}

# Retain the exact computation script sources used in this run.
# Args: directory absolute run path, source_hashes named SHA-256 vector.
# Returns invisible NULL or an error if the copied bytes differ.
snapshot_tts_cv_sources <- function(directory, source_hashes) {
  scripts <- file.path(directory, "scripts")
  for (name in names(source_hashes)) {
    target <- file.path(scripts, name)
    if (file.exists(target)) next
    if (!dir.exists(dirname(target))) dir.create(dirname(target), recursive = TRUE)
    if (!file.copy(file.path(.tts_cv_runner_directory, name), target)) {
      stop("Could not save computation source ", name, call. = FALSE)
    }
  }
  if (!identical(tts_cv_sha256(scripts, names(source_hashes)), source_hashes)) {
    stop("Saved computation script checksums do not match the run plan.", call. = FALSE)
  }
  invisible(NULL)
}

# Append short timestamped lines to the analysis log in its run directory.
# Args: directory character(1) path and ... character messages. Returns NULL.
append_tts_cv_log <- function(directory, ...) {
  stamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "America/New_York")
  cat(paste0(stamp, " ", c(...), "\n"), file = file.path(directory, "run.log"), append = TRUE, sep = "")
  invisible(NULL)
}

# Run only missing folds, using one process per fold and one atomic checkpoint.
# Args: plan from plan_tts_cv_run(), directory absolute run path. Returns a
# length-K list of validated fold checkpoint lists, in numeric fold order.
run_tts_cv_folds <- function(plan, directory) {
  checkpoint_dir <- file.path(directory, "folds")
  if (!dir.exists(checkpoint_dir) && !dir.create(checkpoint_dir)) {
    stop("Could not create checkpoint directory ", checkpoint_dir, call. = FALSE)
  }
  folds <- seq_len(plan$used_k)
  files <- file.path(checkpoint_dir, sprintf("fold_%03d.rds", folds))
  checkpoints <- vector("list", length(folds))
  for (fold in folds) {
    checkpoints[fold] <- list(read_tts_cv_checkpoint(files[fold], plan, fold, directory))
    if (!is.null(checkpoints[[fold]])) append_tts_cv_log(directory, paste("Reused checkpoint for fold", fold))
  }
  pending <- folds[vapply(checkpoints, is.null, logical(1))]
  if (length(pending)) {
    blocks <- plan$cohort$blocks[match(plan$manifest$row_id, plan$cohort$blocks$row_id), , drop = FALSE]
    workers <- min(length(pending), plan$workers)
    if (workers == 1L) {
      lapply(pending, fit_and_save_tts_cv_fold, plan = plan, blocks = blocks, files = files, directory = directory)
    } else {
      results <- parallel::mclapply(pending, fit_and_save_tts_cv_fold, plan = plan, blocks = blocks, files = files,
                                     directory = directory, mc.cores = workers, mc.preschedule = FALSE,
                                     mc.set.seed = FALSE)
      failed <- vapply(results, inherits, logical(1), "try-error") | vapply(results, is.null, logical(1))
      if (any(failed)) {
        for (index in which(failed)) {
          detail <- if (is.null(results[[index]])) "Worker exited without a result." else as.character(results[[index]])
          append_tts_cv_log(directory, paste("Failed fold worker", pending[index], detail))
        }
        stop("One or more fold workers failed: ", paste(pending[failed], collapse = ", "), call. = FALSE)
      }
    }
    for (fold in pending) {
      checkpoints[fold] <- list(read_tts_cv_checkpoint(files[fold], plan, fold, directory))
      if (is.null(checkpoints[[fold]])) stop("No valid checkpoint for completed fold ", fold, call. = FALSE)
    }
  }
  checkpoints
}

# Fit all candidates for one fold and publish its validated checkpoint.
# Args: fold integer(1), plan as above, eligible blocks aligned to its manifest,
#   files character(K) checkpoint paths, directory absolute run path.
# Returns: checkpoint path character(1). Prediction and error units follow P2.
fit_and_save_tts_cv_fold <- function(fold, plan, blocks, files, directory) {
  started <- proc.time()[["elapsed"]]
  held_out <- plan$manifest$fold == fold
  train <- blocks[!held_out, , drop = FALSE]
  test <- blocks[held_out, , drop = FALSE]
  fits <- vector("list", length(plan$formulas))
  for (index in seq_along(plan$formulas)) {
    model_id <- names(plan$formulas)[index]
    fits[[index]] <- fit_tts_cv_fold(train, test, model_id, plan$formulas[[index]], fold)
  }
  checkpoint <- bind_tts_cv_fit_tables(fits)
  checkpoint$fold <- fold
  checkpoint$cache_key <- plan$cache_key
  validate_tts_cv_checkpoint(checkpoint, plan, fold)
  save_tts_cv_rds(checkpoint, files[fold])
  append_tts_cv_log(directory, sprintf("Completed fold %d in %.2f seconds", fold, proc.time()[["elapsed"]] - started))
  files[fold]
}

# Fit the final diagnostic-only models, reusing an intact refit checkpoint.
# Args: plan as above and directory absolute run path. Returns one checkpoint
# with fit scope full_data, original variance units, and no prediction rows.
run_tts_cv_full_refits <- function(plan, directory) {
  path <- file.path(directory, "folds", "full_refits.rds")
  checkpoint <- read_tts_cv_checkpoint(path, plan, NA_integer_, directory)
  if (!is.null(checkpoint)) return(checkpoint)
  fits <- vector("list", length(plan$formulas))
  for (index in seq_along(plan$formulas)) {
    model_id <- names(plan$formulas)[index]
    fits[[index]] <- fit_tts_cv_full(plan$cohort$blocks, model_id, plan$formulas[[index]])
  }
  checkpoint <- bind_tts_cv_fit_tables(fits)
  checkpoint$fold <- NA_integer_
  checkpoint$cache_key <- plan$cache_key
  validate_tts_cv_checkpoint(checkpoint, plan, NA_integer_)
  save_tts_cv_rds(checkpoint, path)
  append_tts_cv_log(directory, "Completed full-data diagnostic refits")
  checkpoint
}

# Read a resumable checkpoint, logging corrupt or mismatched artifacts for refit.
# Args: path character(1), plan as above, fold integer(1) or NA for full refits,
# and directory absolute run path. Returns a validated list or NULL.
read_tts_cv_checkpoint <- function(path, plan, fold, directory) {
  if (!file.exists(path)) return(NULL)
  tryCatch({
    saved <- readRDS(path)
    validate_tts_cv_checkpoint(saved, plan, fold)
    saved
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Invalid checkpoint", basename(path), conditionMessage(failure)))
    NULL
  })
}

# Check checkpoint identity and model/row keys before accepting a saved fold.
# Args: saved checkpoint list, plan as above, fold integer(1) or NA for full
#   refits. Returns invisible NULL or an error. Key validation has no units.
validate_tts_cv_checkpoint <- function(saved, plan, fold) {
  if (!is.list(saved) || !identical(saved$cache_key, plan$cache_key) || !identical(saved$fold, fold)) {
    stop("Checkpoint cache identity or fold differs from the plan.", call. = FALSE)
  }
  model_ids <- names(plan$formulas)
  fit_scope <- if (is.na(fold)) "full_data" else "fold"
  key_cols <- c("model_id", "fold", "fit_scope")
  diagnostics <- saved$diagnostics
  variance <- saved$variance_components
  validate_tts_cv_columns(diagnostics, key_cols, "checkpoint diagnostics")
  validate_tts_cv_columns(variance, c(key_cols, "grp", "var1", "var2", "vcov", "sdcor"), "checkpoint variance")
  planned <- plan$fit_plan[plan$fit_plan$fit_scope == fit_scope &
                            (is.na(fold) | plan$fit_plan$fold == fold), , drop = FALSE]
  validate_tts_cv_columns(diagnostics, c("formula", "n_test"), "checkpoint diagnostics")
  if (nrow(diagnostics) != length(model_ids) || !setequal(diagnostics$model_id, model_ids) ||
      !all(diagnostics$fit_scope %in% fit_scope) ||
      !isTRUE(all(if (is.na(fold)) is.na(diagnostics$fold) else diagnostics$fold == fold)) ||
      !identical(gsub("[[:space:]]", "", diagnostics$formula),
                 gsub("[[:space:]]", "", planned$formula[match(diagnostics$model_id, planned$model_id)]))) {
    stop("Checkpoint diagnostics differ from the planned model/fold keys.", call. = FALSE)
  }
  if (!all(variance$fit_scope %in% fit_scope) || !all(variance$model_id %in% setdiff(model_ids, "M5")) ||
      !isTRUE(all(if (is.na(fold)) is.na(variance$fold) else variance$fold == fold)) ||
      anyDuplicated(variance[, c("model_id", "grp", "var1", "var2"), drop = FALSE])) {
    stop("Checkpoint variance components have invalid model/fold keys.", call. = FALSE)
  }
  held_out <- if (is.na(fold)) integer() else which(plan$manifest$fold == fold)
  if (!isTRUE(all(diagnostics$n_test == length(held_out)))) {
    stop("Checkpoint test block counts differ from the manifest.", call. = FALSE)
  }
  align_tts_cv_squared_errors(saved$predictions, plan$manifest[held_out, , drop = FALSE], model_ids)
  invisible(NULL)
}

# Bind the prediction, diagnostic and variance tables from individual fits.
# Args: fits nonempty list of P2 fit lists or checkpoint lists. Returns the same
# three data.frames with row counts summed and original units retained.
bind_tts_cv_fit_tables <- function(fits) {
  list(predictions = do.call(rbind, lapply(fits, `[[`, "predictions")),
       diagnostics = do.call(rbind, lapply(fits, `[[`, "diagnostics")),
       variance_components = do.call(rbind, lapply(fits, `[[`, "variance_components")))
}

# Assemble the eight scientific output tables after all checkpoints are valid.
# Args: plan as above, folds list of validated checkpoints, full validated refit
# checkpoint. Returns named data.frames in P1-P3 predictor/score units.
tts_cv_output_tables <- function(plan, folds, full) {
  fits <- bind_tts_cv_fit_tables(c(folds, list(full)))
  manifest <- plan$manifest
  scores <- score_tts_cv(fits$predictions, manifest)
  manifest$seed <- plan$cache_key$seed
  manifest$requested_k <- plan$requested_k
  manifest$used_k <- plan$used_k
  manifest$blocks_sha256 <- plan$cache_key$input_sha256[["blocks.csv"]]
  manifest$audit_sha256 <- plan$cache_key$input_sha256[["audit.csv"]]
  manifest$session_paths_sha256 <- plan$cache_key$input_sha256[["session_paths.csv"]]
  c(list(fold_manifest = manifest, predictions = fits$predictions), scores,
    list(diagnostics = fits$diagnostics, variance_components = fits$variance_components))
}

# Return the basenames of the eight required scientific CSVs. Input: none.
# Output: character(8) paths relative to a run directory.
tts_cv_table_names <- function() {
  c("fold_manifest", "predictions", "session_scores", "mouse_scores", "model_scores", "contrasts",
    "diagnostics", "variance_components")
}

# Return required run artifacts, including computation source snapshots.
# Input: none. Output: relative character file paths in validation order.
tts_cv_required_outputs <- function() {
  c(paste0(tts_cv_table_names(), ".csv"), "cohort_audit.csv", "session_support.csv", "training_support.csv",
    "metadata.rds", "run.log", "SUMMARY.md", file.path("scripts", tts_cv_source_names()))
}

# Verify a marker and the currently saved bytes before reusing completed results.
# Args: directory character(1), cache_key exact plan identity list. Returns
# logical(1); a missing/altered required artifact invalidates the marker.
tts_cv_result_is_complete <- function(directory, cache_key) {
  path <- file.path(directory, "complete.rds")
  if (!file.exists(path)) return(FALSE)
  tryCatch({
    marker <- readRDS(path)
    identical(marker$cache_key, cache_key) &&
      identical(marker$files_sha256, tts_cv_sha256(directory, tts_cv_required_outputs()))
  }, error = function(failure) FALSE)
}

# Save validated tables and provenance, publishing the completion marker last.
# Args: tables named data.frames of eight scientific outputs, plan and metadata
# lists as above, directory absolute run path, started process elapsed time in
# seconds at the beginning of this attempt. Returns invisible NULL.
publish_tts_cv_results <- function(tables, plan, metadata, directory, started) {
  if (!setequal(names(tables), tts_cv_table_names())) stop("Incomplete TTS CV tables.", call. = FALSE)
  tables$cohort_audit <- plan$cohort$audit
  tables$session_support <- plan$support
  tables$training_support <- plan$training_support
  for (name in names(tables)) {
    path <- file.path(directory, paste0(name, ".csv"))
    utils::write.csv(tables[[name]], path, row.names = FALSE)
    reloaded <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (!identical(names(reloaded), names(tables[[name]])) || nrow(reloaded) != nrow(tables[[name]])) {
      stop("Saved TTS CV table failed round-trip validation: ", name, call. = FALSE)
    }
  }

  diagnostics <- tables$diagnostics
  with_messages <- which(!is.na(diagnostics$message) & nzchar(diagnostics$message))
  if (length(with_messages)) {
    rows <- diagnostics[with_messages, ]
    append_tts_cv_log(directory, paste(rows$fit_scope, rows$fold, rows$model_id, rows$status, rows$message))
  }
  metadata$elapsed_seconds <- proc.time()[["elapsed"]] - started
  metadata$completed_at <- Sys.time()
  append_tts_cv_log(directory, sprintf("Saved and validated all numeric tables after %.2f seconds", metadata$elapsed_seconds))
  write_tts_cv_summary(directory, plan, tables$model_scores, metadata, diagnostics)
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  marker <- list(cache_key = plan$cache_key, files_sha256 = tts_cv_sha256(directory, tts_cv_required_outputs()))
  save_tts_cv_rds(marker, file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Write a scientific run summary from the just-validated cohort and model scores.
# Args: directory absolute run path, plan and metadata lists, model_scores
# data.frame(7, p) with RMSE in choices, and a diagnostic data.frame of folded
# and full fits. Returns invisible NULL after writing SUMMARY.md.
write_tts_cv_summary <- function(directory, plan, model_scores, metadata, diagnostics) {
  coverage <- sprintf("%d/%d", model_scores$n_scored, model_scores$n_expected)
  primary <- ifelse(is.finite(model_scores$rmse_equal_session), sprintf("%.3f", model_scores$rmse_equal_session), "Unavailable")
  notes <- tts_cv_fold_notes(diagnostics, model_scores)
  common_count <- tts_cv_common_block_count(model_scores)
  headings <- c("Model", "Coverage status", "Scored blocks", "Primary RMSE (choices)")
  cells <- cbind(model_scores$model_id, model_scores$status, coverage, primary)
  if (!is.na(common_count)) {
    common <- model_scores$rmse_common_equal_session
    headings <- c(headings, "Common-block RMSE (choices)")
    cells <- cbind(cells, ifelse(is.finite(common), sprintf("%.3f", common), "Unavailable"))
  }
  headings <- c(headings, "Fold diagnostics")
  cells <- cbind(cells, notes)
  table <- apply(rbind(headings, rep("---", length(headings)), cells), 1L,
    function(row) paste0("| ", paste(row, collapse = " | "), " |"))
  text <- c("# TTS cross-validation", "",
            "Predict choices before the first correct response in held-out blocks of known sessions.", "",
            sprintf("The analysis included %d eligible blocks across %d sessions and %d mice.",
                    nrow(plan$manifest), nrow(plan$support), length(unique(plan$support$mouse))),
            sprintf("The seed was %d. Requested %d folds and used %d.", plan$cache_key$seed, plan$requested_k, plan$used_k),
            paste("Computation scripts are archived in `scripts/`. This run used", metadata$cache_key$r_version),
            sprintf("The final run attempt took %.2f seconds.", metadata$elapsed_seconds), "",
            "## Held-out prediction error", "",
            "Primary RMSE weights sessions equally and measures prediction error in choices. Only models with complete coverage have a primary RMSE.",
            if (!is.na(common_count)) sprintf("Common-block RMSE compares the same %d of %d blocks across candidates with scores.",
              common_count, nrow(plan$manifest)),
            "[Fold and full-fit diagnostics](diagnostics.csv)", "", table, "",
            "## Sessions", "", paste0("- ", plan$support$session))
  if (!is.null(metadata$historical_source_drift)) {
    text <- c(text, "", "## Historical source comparison", "", metadata$historical_source_drift$note)
  }
  writeLines(text, file.path(directory, "SUMMARY.md"))
  invisible(NULL)
}

# Load and reconcile all three saved tables without reopening source sessions.
#
# Args:
#   cohort_dir: character(1) filesystem path containing blocks.csv, audit.csv
#     and session_paths.csv from the same prepared TTS run.
#
# Returns:
#   list(blocks, audit, sessions) of data.frames in their respective file orders.
#   blocks has one row per eligible original block, with tts in choices, nrew
#   in previous rewarded trials, and side factored (right reference). audit has
#   one row per original block with its first-block and inclusion flags. sessions
#   has one row per declared session, including those with zero eligible blocks.
#   Other CSV columns are retained. Malformed or inconsistent identities fail.
read_tts_cv_cohort <- function(cohort_dir) {
  if (!is.character(cohort_dir) || length(cohort_dir) != 1L || is.na(cohort_dir) ||
      !dir.exists(cohort_dir)) stop("Missing TTS CV cohort directory: ", cohort_dir, call. = FALSE)

  owners <- c(mouse = "character", session = "character")
  block_keys <- c(owners, row_id = "character", block_ix = "numeric", is_first_block = "logical")
  blocks <- read_tts_cv_csv(file.path(cohort_dir, "blocks.csv"),
                           c(block_keys, tts = "numeric", nrew = "numeric", side = "character"))
  audit <- read_tts_cv_csv(file.path(cohort_dir, "audit.csv"),
                          c(block_keys, included = "logical", exclusion_reason = "character"))
  sessions <- read_tts_cv_csv(file.path(cohort_dir, "session_paths.csv"), owners)

  validate_tts_cv_roster(sessions)
  validate_tts_cv_block_keys(blocks, sessions, "blocks.csv")
  validate_tts_cv_block_keys(audit, sessions, "audit.csv")
  validate_tts_cv_model_inputs(blocks)
  if (anyNA(audit$included) || anyNA(audit$is_first_block) || anyNA(blocks$is_first_block)) {
    stop("Cohort audit inclusion and first-block markers must be nonmissing.", call. = FALSE)
  }
  if (!setequal(blocks$row_id, audit$row_id[audit$included])) {
    stop("Included audit row IDs must match the blocks table one-to-one.", call. = FALSE)
  }
  audit_rows <- match(blocks$row_id, audit$row_id)
  if (any(blocks$mouse != audit$mouse[audit_rows] | blocks$session != audit$session[audit_rows] |
          blocks$block_ix != audit$block_ix[audit_rows])) {
    stop("Block identity keys differ between blocks.csv and audit.csv for the same row_id.", call. = FALSE)
  }
  if (any(blocks$is_first_block) || any(audit$is_first_block[audit_rows])) {
    stop("The frozen cohort's included rows must exclude first blocks.", call. = FALSE)
  }
  blocks$side <- factor(blocks$side, levels = c("right", "left"))
  list(blocks = blocks, audit = audit, sessions = sessions)
}

# Read one cohort CSV, forcing required column types even for zero-row tables.
# Args: path character(1) file path, col_classes named character vector of
#   required columns and their read.csv classes. Units are set by the source.
# Returns: data.frame(n_rows, n_file_columns), retaining file order and names.
read_tts_cv_csv <- function(path, col_classes) {
  if (!file.exists(path) || dir.exists(path)) stop("Missing cohort CSV: ", path, call. = FALSE)
  header <- utils::read.csv(path, nrows = 0L, check.names = FALSE, stringsAsFactors = FALSE)
  validate_tts_cv_columns(header, names(col_classes), basename(path))
  if (anyDuplicated(names(header))) stop("Duplicate column names in ", path, call. = FALSE)
  utils::read.csv(path, colClasses = col_classes, check.names = FALSE, stringsAsFactors = FALSE)
}

# Parse the documented TTS CV CLI options, rejecting unknown/missing values.
# Args: arguments character vector from commandArgs(TRUE). Returns named list.
parse_tts_cv_options <- function(arguments) {
  flags <- c("--dry-run", "--rerun")
  values <- c("--cohort-dir", "--output-root", "--seed", "--folds", "--workers")
  options <- list(seed = 0L, folds = 10L, dry_run = FALSE, rerun = FALSE)
  index <- 1L
  while (index <= length(arguments)) {
    option <- arguments[index]
    if (!option %in% c(flags, values)) stop("Unknown TTS CV option: ", option, call. = FALSE)
    name <- gsub("-", "_", substring(option, 3L))
    if (option %in% flags) {
      options[[name]] <- TRUE
    } else {
      index <- index + 1L
      if (index > length(arguments) || startsWith(arguments[index], "--")) {
        stop("Missing value for ", option, call. = FALSE)
      }
      options[[name]] <- arguments[index]
    }
    index <- index + 1L
  }
  if (is.null(options$cohort_dir) || is.null(options$output_root)) {
    stop("Use --cohort-dir and --output-root to specify the TTS CV input and output directories.", call. = FALSE)
  }
  options
}

# Run the command-line interface or print the dry-run support without fitting.
# Input: none, reads commandArgs(TRUE). Returns the run directory or plan invisibly.
main_tts_cv <- function() {
  options <- parse_tts_cv_options(commandArgs(TRUE))
  result <- run_tts_cv(options$cohort_dir, options$output_root,
                       seed = suppressWarnings(as.numeric(options$seed)),
                       requested_k = suppressWarnings(as.numeric(options$folds)),
                       workers = if (!is.null(options$workers)) suppressWarnings(as.numeric(options$workers)),
                       dry_run = options$dry_run, rerun = options$rerun)
  if (options$dry_run) {
    cat(sprintf("TTS CV dry run: requested K %d, used K %d, feasible %s\n",
                result$requested_k, result$used_k, result$feasible))
    cat(sprintf("%d eligible blocks in %d sessions across %d mice\n", sum(result$support$n_eligible),
                nrow(result$support), length(unique(result$support$mouse))))
    if (nrow(result$support)) {
      cat(sprintf("Eligible blocks per session: %d to %d\n", min(result$support$n_eligible), max(result$support$n_eligible)))
    }
    cat(sprintf("%d fold fits, %d full-data refits, %d workers\n", sum(result$fit_plan$fit_scope == "fold"),
                sum(result$fit_plan$fit_scope == "full_data"), result$workers))
    if (any(result$support$limiting)) {
      print(result$support[result$support$limiting, c("mouse", "session", "n_eligible")], row.names = FALSE)
    }
  } else cat(result, "\n", sep = "")
  invisible(result)
}

if (sys.nframe() == 0L) main_tts_cv()
