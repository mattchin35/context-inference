# Load the frozen TTS cohort used for known-session cross-validation.
.tts_cv_runner_file <- NULL
for (.tts_cv_runner_frame in rev(sys.frames())) {
  if (!is.null(.tts_cv_runner_frame$ofile)) {
    .tts_cv_runner_file <- .tts_cv_runner_frame$ofile
    break
  }
}
if (is.null(.tts_cv_runner_file)) {
  .tts_cv_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
}
source(file.path(dirname(normalizePath(.tts_cv_runner_file, mustWork = TRUE)), "tts_cv.R"), local = TRUE)
rm(.tts_cv_runner_file, .tts_cv_runner_frame)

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
