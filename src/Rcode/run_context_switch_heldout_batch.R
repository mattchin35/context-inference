# Run the full frozen held-out roster using the shared single-session workflow.

.heldout_batch_file <- NULL
.heldout_batch_frame <- NULL
for (.heldout_batch_frame in rev(sys.frames())) {
  if (!is.null(.heldout_batch_frame$ofile)) {
    .heldout_batch_file <- .heldout_batch_frame$ofile
    break
  }
}
if (is.null(.heldout_batch_file)) {
  .heldout_batch_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.heldout_batch_file)) .heldout_batch_file <- gsub("~+~", " ", .heldout_batch_file, fixed = TRUE)
}
source(file.path(dirname(normalizePath(.heldout_batch_file, mustWork = TRUE)), "run_context_switch_heldout.R"), local = TRUE)
rm(.heldout_batch_file, .heldout_batch_frame)

# Inputs: cohort, whole-session reference and output-root paths; positive
# worker count or NULL, and logical flags. Returns an absolute completed run
# directory or an in-memory read-only plan. Fits are parallel across sessions.
run_context_switch_heldout_batch <- function(cohort_dir, choice_run, output_root, workers = NULL,
                                            dry_run = FALSE, rerun = FALSE) {
  run_heldout_request(cohort_dir, choice_run, output_root, session_id = NULL, workers, dry_run, rerun)
}

if (sys.nframe() == 0L) {
  print_heldout_request(do.call(run_context_switch_heldout_batch, parse_heldout_cli(commandArgs(TRUE), batch = TRUE)))
}
