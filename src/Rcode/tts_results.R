# Persistence and provenance for the SAC TTS computations.
for (.tts_results_frame in rev(sys.frames())) {
  if (!is.null(.tts_results_frame$ofile)) {
    .tts_results_directory <- dirname(normalizePath(.tts_results_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.tts_results_directory, "source_utils.R"), local = TRUE)
source_rcode("tts_modeling.R")
rm(.tts_results_frame)

# Save a complete result without overwriting any existing result directory.
# Args: result named list with blocks/audit/parameters/predictions/cv/status/meta
#   from the TTS fitting functions, optionally population/exemplar/session tables;
#   output_dir character(1) filesystem path that does not yet exist.
# Returns: absolute character(1) result directory. RDS preserves all types, shapes
#   and trial/reward units; CSV files are numeric inspection exports. Writes the
#   result.rds completion artifact last, after tables, log and script snapshots.
save_tts_results <- function(result, output_dir) {
  required <- c("blocks", "audit", "parameters", "predictions", "cv", "status", "meta")
  if (!is.list(result) || !all(required %in% names(result))) stop("Incomplete TTS result contract.")
  output_dir <- tts_absolute_path(output_dir)
  if (file.exists(output_dir)) stop("Output directory already exists; refusing to overwrite: ", output_dir)
  if (!dir.create(output_dir, recursive = TRUE)) stop("Could not create output directory: ", output_dir)
  tables <- result[c("blocks", "audit", "parameters", "predictions", "status")]
  tables$cv_folds <- result$cv$folds
  tables$cv_curves <- result$cv$curves
  for (name in c("exemplars", "exemplar_predictions", "session_paths")) {
    if (is.data.frame(result[[name]])) tables[[name]] <- result[[name]]
  }
  if (!is.null(result$population)) {
    for (name in c("comparison", "predictions", "random_effects")) {
      tables[[paste0("population_", name)]] <- result$population[[name]]
    }
  }
  for (name in names(tables)) {
    if (is.data.frame(tables[[name]])) {
      utils::write.csv(tables[[name]], file.path(output_dir, paste0(name, ".csv")), row.names = FALSE)
    }
  }
  script_dir <- file.path(output_dir, "scripts")
  dir.create(script_dir)
  script_sources <- file.path(.tts_results_directory, c("run_tts_session.R", "run_tts_batch.R"))
  if (!all(file.copy(script_sources, script_dir, overwrite = FALSE))) stop("Could not save script snapshots.")
  sessions <- unique(as.character(result$audit$session))
  elapsed <- if (is.null(result$meta$elapsed_seconds)) NA_real_ else result$meta$elapsed_seconds
  log <- c("status: complete", paste("generator:", result$meta$generator),
           paste("analysis_version:", result$meta$analysis_version), paste("seed:", result$meta$seed),
           paste("alpha:", result$meta$alpha), paste("elapsed_seconds:", elapsed),
           paste("sessions:", paste(sessions, collapse = ", ")),
           "Session fit statuses:", capture.output(print(result$status, row.names = FALSE)))
  if (!is.null(result$population)) {
    log <- c(log, "Population diagnostics:", capture.output(print(result$population$comparison, row.names = FALSE)))
  }
  writeLines(log, file.path(output_dir, "run.log"))
  summary <- c("# SAC TTS analysis", "", "Goal: describe trials before first correct choice",
               "as a function of preceding rewarded trials and side, and inspect exemplar adequacy.",
               "", paste("Sessions:", paste(sessions, collapse = ", ")),
               "", "Computation scripts: run_tts_session.R and run_tts_batch.R.",
               "The scripts/ copies are provenance snapshots and still depend on the project modules.",
               "", "The side-free fit describes overall session intercept, reward sensitivity and residual spread.",
               "The interaction fit describes side differences; neither alone establishes a cognitive strategy.")
  if (!is.null(result$population)) {
    summary <- c(summary, "", "Population candidates describe shared effects and session/mouse variation.",
                 "AIC/BIC and convergence/singularity diagnostics are exported without forcing a winner.")
  }
  writeLines(summary, file.path(output_dir, "SUMMARY.md"))
  saveRDS(result, file.path(output_dir, "result.rds"))
  output_dir
}

# Load the original named result list; units/shapes/classes are unchanged.
# Args: result_dir character(1) path. Returns the saved TTS result list.
load_tts_results <- function(result_dir) {
  path <- file.path(result_dir, "result.rds")
  if (!file.exists(path)) stop("No completed TTS result at ", result_dir)
  readRDS(path)
}

# Return explicit, side-neutral exemplar parameters; no fitting or HMM changes.
# Input: none. Returns data.frame(4,4); intercept/SD in trials, slope in
#   trials per previous rewarded trial. Values match block_exemplar_models.py.
default_tts_exemplars <- function() {
  data.frame(name = c("expert_inf", "expert_rl", "naive_inf", "naive_rl"),
             intercept = c(2, 2, 6, 4), reward_slope = c(0, 0.5, 0, 1),
             residual_sd = c(2, 2, 5, 5), stringsAsFactors = FALSE)
}

# Return absolute computation-source paths for provenance/cache validation.
# Input: none. Returns character vector of R source paths. Plotting sources are
#   deliberately excluded so editing a figure does not invalidate scientific fits.
tts_source_files <- function() {
  file.path(.tts_results_directory, c("tts_results.R", "tts_data.R", "tts_modeling.R",
                                     "block_residual_modeling.R", "source_utils.R",
                                     "preprocessing/block_preprocessing.R", "preprocessing/common_preprocessing.R",
                                     "run_tts_session.R", "run_tts_batch.R"))
}

# Construct plain reproducibility metadata, excluding scheduling/display choices.
# Args: input_csv character paths; analysis_version character(1); seed integer(1);
#   alpha numeric(1); min_valid_blocks integer(1); source_files character paths;
#   exemplars data.frame as documented by predict_tts_exemplars().
# Returns: named list with input/source MD5 checksums, fit parameters, R/package
#   versions and exemplars. Counts/parameters retain their original physical units.
tts_cache_metadata <- function(input_csv, analysis_version, seed, alpha, min_valid_blocks,
                               source_files = tts_source_files(), exemplars = default_tts_exemplars()) {
  list(input_checksums = tools::md5sum(normalizePath(input_csv, mustWork = TRUE)),
       source_checksums = tools::md5sum(normalizePath(source_files, mustWork = TRUE)),
       analysis_version = analysis_version, seed = seed, alpha = alpha,
       min_valid_blocks = min_valid_blocks, exemplars = exemplars,
       r_version = R.version.string, package_versions = tts_package_versions())
}

# Return a named character vector of computation-package versions, no units.
# Input: none. Missing namespaces are explicit, rather than installed implicitly.
tts_package_versions <- function() {
  packages <- c("glmnet", "lme4")
  versions <- stats::setNames(rep("not installed", length(packages)), packages)
  for (package in packages) {
    if (requireNamespace(package, quietly = TRUE)) versions[package] <- as.character(utils::packageVersion(package))
  }
  versions
}

# Resolve a scalar filesystem path, including not-yet-created output locations.
# Args: path character(1), must_exist logical(1). Returns absolute character(1).
tts_absolute_path <- function(path, must_exist = FALSE) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) stop("Expected one filesystem path.")
  path <- path.expand(path)
  if (!startsWith(path, "/")) path <- file.path(getwd(), path)
  normalizePath(path, mustWork = must_exist)
}

# Choose a fresh analysis-name/date/time directory; no files are created here.
# Args: output_root,label character(1). Returns absolute character(1) path.
# Timestamps explicitly use the user's America/New_York timezone.
tts_new_run_directory <- function(output_root, label) {
  timestamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  label <- gsub("[^A-Za-z0-9_.-]", "_", label)
  base <- file.path(tts_absolute_path(output_root), paste0("sac_tts_", timestamp, "_", label))
  path <- base
  suffix <- 1L
  while (file.exists(path)) {
    path <- paste0(base, "_", suffix)
    suffix <- suffix + 1L
  }
  path
}

# Find a completed exact cache match without modifying any previous run.
# Args: output_root character(1); cache_key list from tts_cache_metadata().
# Returns: character(1) path or NULL. Incomplete/unreadable artifacts are ignored.
find_tts_cached_result <- function(output_root, cache_key) {
  if (!dir.exists(output_root)) return(NULL)
  directories <- sort(list.dirs(output_root, recursive = FALSE, full.names = TRUE), decreasing = TRUE)
  for (directory in directories) {
    path <- file.path(directory, "result.rds")
    if (!file.exists(path)) next
    result <- tryCatch(readRDS(path), error = identity)
    if (!inherits(result, "error") && identical(result$meta$cache_key, cache_key)) return(directory)
  }
  NULL
}

# Annotate a successful computation with the exact run inputs and runtime.
# Args: result list; cache_key list; elapsed_seconds numeric(1), seconds.
# Returns: result list with augmented meta, preserving scientific tables/units.
add_tts_run_metadata <- function(result, cache_key, elapsed_seconds) {
  result$meta$cache_key <- cache_key
  result$meta$analysis_version <- cache_key$analysis_version
  result$meta$seed <- cache_key$seed
  result$meta$alpha <- cache_key$alpha
  result$meta$min_valid_blocks <- cache_key$min_valid_blocks
  result$meta$package_versions <- cache_key$package_versions
  result$meta$r_version <- cache_key$r_version
  result$meta$elapsed_seconds <- elapsed_seconds
  result$meta$run_time <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "America/New_York")
  result
}

# Persist a failed run's error and parameters; no completed-cache artifact is made.
# Args: directory character(1), error condition, cache_key list, elapsed seconds.
# Returns invisible NULL. Existing directories are never overwritten.
write_tts_failure_log <- function(directory, error, cache_key, elapsed_seconds) {
  if (file.exists(directory)) stop("Refusing to overwrite failed-run directory: ", directory)
  dir.create(directory, recursive = TRUE)
  writeLines(c("status: error", paste("error:", conditionMessage(error)),
               paste("seed:", cache_key$seed), paste("alpha:", cache_key$alpha),
               paste("analysis_version:", cache_key$analysis_version),
               paste("inputs:", paste(names(cache_key$input_checksums), collapse = ", ")),
               paste("elapsed_seconds:", elapsed_seconds)), file.path(directory, "run.log"))
  invisible(NULL)
}

# Parse a small documented set of --option value arguments and boolean flags.
# Args: arguments character vector from commandArgs(TRUE).
# Returns: named list; numeric/date conversions belong to the entry scripts.
tts_cli_options <- function(arguments) {
  options <- list(dry_run = FALSE, rerun = FALSE)
  flags <- c("--dry-run", "--rerun")
  values <- c("--input-csv", "--output-root", "--data-root", "--seed", "--workers", "--dates")
  index <- 1L
  while (index <= length(arguments)) {
    option <- arguments[index]
    if (!option %in% c(flags, values)) stop("Unknown option: ", option)
    name <- gsub("-", "_", substring(option, 3))
    if (option %in% flags) options[[name]] <- TRUE else {
      if (index == length(arguments) || startsWith(arguments[index + 1L], "--")) stop("Missing value for ", option)
      index <- index + 1L
      options[[name]] <- arguments[index]
    }
    index <- index + 1L
  }
  options
}
