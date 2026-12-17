# Classify the full criterion roster with the same primary session rule.
.classification_batch_file <- NULL
for (.classification_batch_frame in rev(sys.frames())) {
  if (!is.null(.classification_batch_frame$ofile)) {
    .classification_batch_file <- .classification_batch_frame$ofile
    break
  }
}
if (is.null(.classification_batch_file)) {
  .classification_batch_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.classification_batch_file)) {
    .classification_batch_file <- gsub("~+~", " ", .classification_batch_file, fixed = TRUE)
  }
}
source(file.path(dirname(normalizePath(.classification_batch_file, mustWork = TRUE)), "run_tts_session_classification.R"), local = TRUE)
rm(.classification_batch_file, .classification_batch_frame)

# Classify all verified saved criterion sessions. Args:
# source_run/output_root character paths, workers count or NULL, logical
# dry_run/rerun/expanded flags, and optional ranked roster, registry and
# reference as in run_classification_request(). Returns a plan or completed path.
run_tts_session_classification_batch <- function(source_run, output_root, workers = NULL, dry_run = FALSE,
                                                 rerun = FALSE, expanded = FALSE, ranked_roster = NULL, rules = NULL,
                                                 reference = NULL) {
  run_classification_request(source_run, output_root, session_id = NULL, workers = workers, dry_run = dry_run,
                             rerun = rerun, expanded = expanded, ranked_roster = ranked_roster, rules = rules,
                             reference = reference)
}

# Whole-roster CLI. Input: commandArgs(TRUE). Returns plan/path invisibly.
main_tts_session_classification_batch <- function() {
  options <- parse_classification_options(commandArgs(TRUE), batch = TRUE)
  print_classification_run(run_tts_session_classification_batch(
    options$source_run, options$output_root,
    workers = if (!is.null(options$workers)) suppressWarnings(as.numeric(options$workers)),
    dry_run = options$dry_run, rerun = options$rerun, expanded = options$expanded))
}

if (sys.nframe() == 0L) main_tts_session_classification_batch()
