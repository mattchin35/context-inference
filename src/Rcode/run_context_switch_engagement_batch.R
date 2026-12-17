# Run engagement analysis across the frozen roster.
.engagement_batch_file <- NULL
.engagement_batch_frame <- NULL
for (.engagement_batch_frame in rev(sys.frames())) {
  if (!is.null(.engagement_batch_frame$ofile)) {
    .engagement_batch_file <- .engagement_batch_frame$ofile
    break
  }
}
if (is.null(.engagement_batch_file)) {
  .engagement_batch_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.engagement_batch_file)) .engagement_batch_file <- gsub("~+~", " ", .engagement_batch_file, fixed = TRUE)
}
source(file.path(dirname(normalizePath(.engagement_batch_file, mustWork = TRUE)), "run_context_switch_engagement.R"), local = TRUE)
rm(.engagement_batch_file, .engagement_batch_frame)

# Args: frozen cohort, verified classification and output-root paths; workers
# positive integer or NULL, logical flags, exact rule keys and optional resolved
# owner paths. Returns a read-only plan or completed path. Parallelism is by session.
run_context_switch_engagement_batch <- function(cohort_dir, classification_run, output_root, workers = NULL,
                                                dry_run = FALSE, rerun = FALSE, rule_id = "fitted_primary",
                                                rule_version = "1", resolved_roster = NULL) {
  run_engagement_request(cohort_dir, classification_run, output_root, session_id = NULL, workers, dry_run, rerun,
                         rule_id, rule_version, resolved_roster)
}

if (sys.nframe() == 0L) {
  print_engagement_request(do.call(run_context_switch_engagement_batch, parse_engagement_cli(commandArgs(TRUE), batch = TRUE)))
}
