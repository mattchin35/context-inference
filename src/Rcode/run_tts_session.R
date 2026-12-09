# Compute one SAC TTS session; source this file to use run_tts_session().
.tts_session_script <- NULL
for (.tts_session_frame in rev(sys.frames())) {
  if (!is.null(.tts_session_frame$ofile)) {
    .tts_session_script <- .tts_session_frame$ofile
    break
  }
}
if (is.null(.tts_session_script)) {
  .tts_session_script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
}
source(file.path(dirname(normalizePath(.tts_session_script, mustWork = TRUE)), "tts_results.R"), local = TRUE)
rm(.tts_session_script, .tts_session_frame)

# Load, fit and save one session, or reuse its exact completed cache match.
#
# Args:
#   input_csv: character(1) block-performance CSV; row types/units follow
#     prepare_tts_blocks(). Source data are only read.
#   output_root: character(1) parent for new date/time analysis directories.
#   seed: nonnegative integer(1), default 12345, session CV seed.
#   alpha: numeric(1) in [0,1], default .5, elastic-net mixing parameter.
#   min_valid_blocks: integer(1)>=3, default 5, eligible-block threshold.
#   analysis_version: character(1), default sac_tts_v1, scientific version.
#   rerun,dry_run: logical(1), run controls at this I/O boundary only.
# Returns:
#   absolute character(1) completed result directory. If dry_run is TRUE, return
#   a list(input_csv,output_root,seed,analysis_version) without creating outputs.
#   Saved result extends fit_session_tts() with explicit exemplars and their
#   blockwise predictions, population=NULL, and input/source/version provenance.
run_tts_session <- function(input_csv, output_root, seed = 12345, alpha = 0.5,
                            min_valid_blocks = 5L, analysis_version = "sac_tts_v1",
                            rerun = FALSE, dry_run = FALSE) {
  input_csv <- tts_absolute_path(input_csv, must_exist = TRUE)
  output_root <- tts_absolute_path(output_root)
  if (isTRUE(dry_run)) {
    return(list(input_csv = input_csv, output_root = output_root, seed = seed,
                analysis_version = analysis_version))
  }
  cache_key <- tts_cache_metadata(input_csv, analysis_version, seed, alpha, min_valid_blocks)
  if (!isTRUE(rerun)) {
    cached <- find_tts_cached_result(output_root, cache_key)
    if (!is.null(cached)) return(cached)
  }
  label <- sub("_block_performance[.]csv$", "", basename(input_csv))
  label <- sub("[.]csv$", "", label)
  directory <- tts_new_run_directory(output_root, label)
  started <- proc.time()[["elapsed"]]
  result <- tryCatch(
    fit_session_tts(utils::read.csv(input_csv, stringsAsFactors = FALSE), seed, alpha, min_valid_blocks),
    error = identity
  )
  elapsed <- proc.time()[["elapsed"]] - started
  if (inherits(result, "error")) {
    write_tts_failure_log(directory, result, cache_key, elapsed)
    stop(result)
  }
  result$population <- NULL
  result$exemplars <- cache_key$exemplars
  result$exemplar_predictions <- predict_tts_exemplars(result$blocks, result$exemplars)
  result <- add_tts_run_metadata(result, cache_key, elapsed)
  save_tts_results(result, directory)
}

# Command-line entry with editable data/run configuration; no work on source().
# Input: none; reads commandArgs(TRUE). Returns invisible result path/plan list.
main_tts_session <- function() {
  config <- list(
    input_csv = paste0("/home/matt/Documents/EXPERIMENTS/contextProjectData/CT024/",
                       "CT024_20260609_latent_inference/processed/",
                       "CT024_2026-06-09_143852_block_performance.csv"),
    seed = 12345, alpha = 0.5, min_valid_blocks = 5L, analysis_version = "sac_tts_v1"
  )
  options <- tts_cli_options(commandArgs(TRUE))
  if (!is.null(options$input_csv)) config$input_csv <- options$input_csv
  if (!is.null(options$seed)) config$seed <- as.numeric(options$seed)
  output_root <- if (is.null(options$output_root)) file.path(dirname(config$input_csv), "sac_tts") else options$output_root
  result <- run_tts_session(config$input_csv, output_root, config$seed, config$alpha,
                            config$min_valid_blocks, config$analysis_version,
                            rerun = options$rerun, dry_run = options$dry_run)
  print(result)
  invisible(result)
}

if (sys.nframe() == 0L) main_tts_session()
