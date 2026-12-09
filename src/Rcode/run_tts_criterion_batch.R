# Run the frozen criterion cohort through the same single-session calculation.
.criterion_batch_file <- NULL
for (.criterion_batch_frame in rev(sys.frames())) {
  if (!is.null(.criterion_batch_frame$ofile)) {
    .criterion_batch_file <- .criterion_batch_frame$ofile
    break
  }
}
if (is.null(.criterion_batch_file)) {
  .criterion_batch_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.criterion_batch_file)) .criterion_batch_file <- gsub("~+~", " ", .criterion_batch_file, fixed = TRUE)
}
source(file.path(dirname(normalizePath(.criterion_batch_file, mustWork = TRUE)), "run_tts_criterion.R"), local = TRUE)
rm(.criterion_batch_file, .criterion_batch_frame)

# Run or reuse the whole frozen roster, with independent workers across sessions.
# Args: cohort_dir/output_root character filesystem paths; workers positive
# integer-valued scalar or NULL; dry_run/rerun logical(1). Original TTS/reward
# units are preserved. Returns the dry-run plan or an absolute review path.
run_tts_criterion_batch <- function(cohort_dir, output_root, workers = NULL, dry_run = FALSE, rerun = FALSE) {
  run_criterion_request(cohort_dir, output_root, session_id = NULL, workers = workers, dry_run = dry_run, rerun = rerun)
}

# Batch CLI. Input: commandArgs(TRUE). Returns a plan/path invisibly.
main_tts_criterion_batch <- function() {
  options <- parse_criterion_options(commandArgs(TRUE), batch = TRUE)
  result <- run_tts_criterion_batch(options$cohort_dir, options$output_root,
                                   workers = if (!is.null(options$workers)) suppressWarnings(as.numeric(options$workers)),
                                   dry_run = options$dry_run, rerun = options$rerun)
  print_criterion_run(result)
}

if (sys.nframe() == 0L) main_tts_criterion_batch()
