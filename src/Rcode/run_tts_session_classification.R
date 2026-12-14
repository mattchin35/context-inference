# Verify a completed criterion source and write primary session labels.
.classification_runner_file <- NULL
for (.classification_runner_frame in rev(sys.frames())) {
  if (!is.null(.classification_runner_frame$ofile)) {
    .classification_runner_file <- .classification_runner_frame$ofile
    break
  }
}
if (is.null(.classification_runner_file)) {
  .classification_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.classification_runner_file)) {
    .classification_runner_file <- gsub("~+~", " ", .classification_runner_file, fixed = TRUE)
  }
}
.classification_runner_directory <- dirname(normalizePath(.classification_runner_file, mustWork = TRUE))
source(file.path(.classification_runner_directory, "run_tts_cv.R"), local = TRUE)
source(file.path(.classification_runner_directory, "tts_session_classification.R"), local = TRUE)
rm(.classification_runner_file, .classification_runner_frame)

# Classify one full session ID from a completed criterion run. Args: source_run
# and output_root paths, session_id character(1), dry_run/rerun logical scalars.
# Returns the verified dry-run plan or an absolute completed output directory.
run_tts_session_classification <- function(source_run, session_id, output_root, dry_run = FALSE, rerun = FALSE) {
  classification_ids(session_id, "session_id")
  if (length(session_id) != 1L) stop("Specify one full session_id.", call. = FALSE)
  run_classification_request(source_run, output_root, session_id, 1L, dry_run, rerun)
}

# Run a scoped classification with the same verified source and label rules.
# Args: paths and flags as above, session_id NULL for whole cohort, workers
# positive integer count or NULL. Returns a verified plan or completed path.
run_classification_request <- function(source_run, output_root, session_id, workers, dry_run, rerun) {
  if (!is.logical(dry_run) || length(dry_run) != 1L || is.na(dry_run) ||
      !is.logical(rerun) || length(rerun) != 1L || is.na(rerun)) {
    stop("dry_run and rerun must be logical scalars.", call. = FALSE)
  }
  plan <- plan_classification_request(source_run, output_root, session_id, workers)
  if (dry_run) return(plan)
  if (!rerun) {
    cached <- find_completed_classification(plan)
    if (!is.null(cached)) return(cached)
  }
  directory <- new_classification_directory(plan$output_root)
  started <- proc.time()[["elapsed"]]
  append_tts_cv_log(directory, paste("Started primary classification with", plan$workers, "session workers"),
                    paste("Sessions", paste(plan$scope$sessions$session, collapse = ", ")))
  tryCatch({
    snapshot_tts_cv_sources(directory, plan$cache_key$source_sha256)
    indices <- seq_len(nrow(plan$roster))
    rows <- if (plan$workers == 1L) {
      lapply(indices, classify_saved_session, plan = plan)
    } else {
      parallel::mclapply(indices, classify_saved_session, plan = plan, mc.cores = plan$workers,
                         mc.preschedule = FALSE, mc.set.seed = FALSE)
    }
    for (index in indices) {
      if (!is.data.frame(rows[[index]]) || nrow(rows[[index]]) != 1L) {
        stop("Could not classify ", plan$roster$session[index], ": ", as.character(rows[[index]]), call. = FALSE)
      }
    }
    labels <- do.call(rbind, rows)
    rownames(labels) <- NULL
    publish_classification(directory, labels, plan, started)
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Primary classification failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Verify source marker and all recorded table/result bytes, then join and rank.
# Args: source_run absolute path. Returns list(roster, support, roster_sha256,
# marker_sha256) for the full completed criterion source in roster order.
read_classification_source <- function(source_run) {
  required <- c("session_results.csv", "session_support.csv", "metadata.rds")
  marker_sha <- tts_cv_sha256(source_run, "complete.rds")[[1L]]
  marker <- readRDS(file.path(source_run, "complete.rds"))
  if (!is.list(marker) || !is.character(marker$output_sha256) ||
      !all(required %in% names(marker$output_sha256)) || anyDuplicated(names(marker$output_sha256)) ||
      any(grepl("(^/|(^|/)\\.\\.(/|$))", names(marker$output_sha256)))) {
    stop("Criterion source completion marker has invalid output checksum identities.", call. = FALSE)
  }
  if (!identical(marker$output_sha256, tts_cv_sha256(source_run, names(marker$output_sha256)))) {
    stop("Criterion source output SHA-256 checksums differ from its completion marker.", call. = FALSE)
  }
  metadata <- readRDS(file.path(source_run, "metadata.rds"))
  if (!is.list(metadata) || !is.list(metadata$cache_key) || !is.list(metadata$cache_key$fit_key) ||
      !identical(metadata$cache_key, marker$cache_key)) {
    stop("Criterion source metadata differs from its completion identity.", call. = FALSE)
  }
  roster_sha <- metadata$cache_key$fit_key$input_sha256["session_paths.csv"]
  if (length(roster_sha) != 1L || is.na(roster_sha) || !grepl("^[a-f0-9]{64}$", roster_sha)) {
    stop("Criterion source is missing the frozen roster SHA-256.", call. = FALSE)
  }
  owner_columns <- c(mouse = "character", session = "character")
  roster <- read_tts_cv_csv(file.path(source_run, "session_results.csv"), c(owner_columns, result_path = "character"))
  support <- read_tts_cv_csv(file.path(source_run, "session_support.csv"), owner_columns)
  roster <- rank_tts_classification_roster(roster)
  classification_ids(support$mouse, "session support mouse")
  classification_ids(support$session, "session support session")
  support_positions <- match(roster$session, support$session)
  if (anyDuplicated(support$session) || anyNA(support_positions) || nrow(support) != nrow(roster) ||
      !identical(roster$mouse, support$mouse[support_positions]) || !setequal(metadata$cache_key$sessions, roster$session)) {
    stop("Criterion roster and support require the same unique mouse/session keys.", call. = FALSE)
  }
  classification_ids(roster$result_path, "criterion result path")
  if (anyDuplicated(roster$result_path) || !is.character(marker$result_md5) ||
      anyDuplicated(names(marker$result_md5)) || !setequal(names(marker$result_md5), roster$result_path)) {
    stop("Criterion source result MD5 identities do not match the roster paths.", call. = FALSE)
  }
  observed_md5 <- suppressWarnings(tools::md5sum(roster$result_path))
  if (anyNA(observed_md5) || !identical(observed_md5, marker$result_md5[roster$result_path])) {
    stop("Criterion session result MD5 checksums differ from the completed source.", call. = FALSE)
  }
  list(roster = roster, support = support[support_positions, , drop = FALSE],
       roster_sha256 = unname(roster_sha), marker_sha256 = marker_sha)
}

# Select scope after full-roster verification and ranking. Args: source/output
# paths, session_id NULL or character(1), workers count or NULL. Returns a plan
# with selected roster/support, source provenance, rule and exact cache key.
plan_classification_request <- function(source_run, output_root, session_id, workers) {
  source_run <- absolute_tts_cv_path(source_run, must_exist = TRUE)
  output_root <- absolute_tts_cv_path(output_root)
  source <- read_classification_source(source_run)
  selected <- if (is.null(session_id)) seq_len(nrow(source$roster)) else which(source$roster$session == session_id)
  if (!length(selected)) stop("Unknown full session_id: ", session_id, call. = FALSE)
  roster <- source$roster[selected, , drop = FALSE]
  support <- source$support[selected, , drop = FALSE]
  scope <- list(type = if (is.null(session_id)) "cohort" else "session",
                sessions = roster[, c("mouse", "session"), drop = FALSE])
  rownames(scope$sessions) <- NULL
  rule <- tts_primary_session_rule()
  sources <- c(tts_cv_source_names(), "tts_session_classification.R", "run_tts_session_classification.R",
               "run_tts_session_classification_batch.R")
  cache_key <- list(analysis_version = "tts_session_classification_v1", source_run = source_run,
                    source_marker_sha256 = source$marker_sha256, roster_sha256 = source$roster_sha256,
                    source_sha256 = tts_cv_sha256(.classification_runner_directory, sources),
                    rule = rule, scope = scope, r_version = R.version.string)
  list(source_run = source_run, output_root = output_root, roster = roster, support = support,
       scope = scope, rule = rule, workers = select_tts_cv_workers(length(selected), workers), cache_key = cache_key)
}

# Open one criterion numerical RDS and add the previously recorded roster rank.
# Args: index integer row in the selected plan, plan from above. Returns one
# label row with original units and dimensionless session_order.
classify_saved_session <- function(index, plan) {
  roster <- plan$roster[index, , drop = FALSE]
  row <- classify_tts_session(readRDS(roster$result_path), plan$support[index, , drop = FALSE])
  row$session_date <- roster$session_date
  row$session_order <- roster$session_order
  row
}

# Allocate a timestamped run directory. Args: output_root absolute path.
# Returns the new absolute path, preserving any preceding run on collision.
new_classification_directory <- function(output_root) {
  if (!dir.exists(output_root)) dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(output_root)) stop("Could not create classification output root.", call. = FALSE)
  stem <- file.path(output_root, paste0("tts_session_classification_",
                                       format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")))
  directory <- stem
  suffix <- 1L
  repeat {
    if (dir.create(directory, showWarnings = FALSE)) return(normalizePath(directory, winslash = "/", mustWork = TRUE))
    if (!file.exists(directory)) stop("Could not create classification run directory.", call. = FALSE)
    directory <- paste0(stem, "_", suffix)
    suffix <- suffix + 1L
  }
}

# Return output artifact paths relative to a run directory. Args: run plan.
# Returns character paths including the canonical labels and code snapshot.
classification_output_files <- function(plan) {
  c("labels.rds", "labels.csv", "metadata.rds", "run.log", "SUMMARY.md",
    file.path("scripts", names(plan$cache_key$source_sha256)))
}

# Reuse only files validated by a complete marker with the same cache key.
# Args: run plan. Returns completed absolute path or NULL.
find_completed_classification <- function(plan) {
  if (!dir.exists(plan$output_root)) return(NULL)
  directories <- list.dirs(plan$output_root, full.names = TRUE, recursive = FALSE)
  directories <- directories[startsWith(basename(directories), "tts_session_classification_")]
  directories <- directories[order(file.info(directories)$mtime, decreasing = TRUE)]
  for (directory in directories) {
    path <- file.path(directory, "complete.rds")
    if (!file.exists(path)) next
    valid <- tryCatch({
      marker <- readRDS(path)
      identical(marker$cache_key, plan$cache_key) &&
        identical(marker$output_sha256, tts_cv_sha256(directory, classification_output_files(plan)))
    }, error = function(failure) FALSE)
    if (isTRUE(valid)) return(normalizePath(directory, winslash = "/", mustWork = TRUE))
  }
  NULL
}

# Save a completed primary review and provenance. Args: directory absolute
# path, labels data.frame(n_selected,p), plan, started elapsed process seconds.
# Returns NULL. CSV is for reporting and RDS preserves the numerical precision.
publish_classification <- function(directory, labels, plan, started) {
  key_columns <- c("mouse", "session")
  if (!identical(labels[, key_columns], plan$scope$sessions) ||
      !all(labels$rule_id %in% plan$rule$id) || !all(labels$rule_version %in% plan$rule$version) ||
      !all(labels$label %in% c("criterion-met", "criterion-unmet", "unavailable"))) {
    stop("Classification rows do not match the selected roster and rule keys.", call. = FALSE)
  }
  save_tts_cv_rds(labels, file.path(directory, "labels.rds"))
  path <- file.path(directory, "labels.csv")
  utils::write.csv(labels, path, row.names = FALSE)
  report_keys <- c(key_columns, "rule_id", "rule_version", "label")
  reloaded <- read_tts_cv_csv(path, stats::setNames(rep("character", length(report_keys)), report_keys))
  if (!identical(reloaded[report_keys], labels[report_keys])) stop("Saved label keys did not round-trip.", call. = FALSE)
  elapsed <- proc.time()[["elapsed"]] - started
  metadata <- list(generator = "run_tts_session_classification", source_run = plan$source_run,
                   source_marker_sha256 = plan$cache_key$source_marker_sha256, roster_sha256 = plan$cache_key$roster_sha256,
                   rule_id = plan$rule$id, rule_version = plan$rule$version, scope = plan$scope,
                   cache_key = plan$cache_key, elapsed_seconds = elapsed, completed_at = Sys.time(),
                   units = c(B = "choices per previous rewarded trial", A = "choices", residual_iqr = "choices"))
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  issues <- labels[labels$label == "unavailable" | (!is.na(labels$warnings) & nzchar(labels$warnings)), , drop = FALSE]
  if (nrow(issues)) append_tts_cv_log(directory, paste(issues$session, issues$label, issues$reason, issues$warnings))
  append_tts_cv_log(directory, sprintf("Validated %d labels after %.2f seconds", nrow(labels), elapsed))
  summary <- c("# Primary session classification", "",
               "Apply the working fitted rule to additive elastic-net estimates at lambda.min.", "",
               sprintf("Across %d sessions, %d met the criterion, %d did not meet it, and %d were unavailable.",
                       nrow(labels), sum(labels$label == "criterion-met"), sum(labels$label == "criterion-unmet"),
                       sum(labels$label == "unavailable")), "",
               "The rule uses an absolute slope below 0.5 choices per previous rewarded trial, an equal-side intercept",
               "of at most 4 choices, and an in-sample residual IQR of at most 3 choices.", "",
               "## Sessions", "", paste0("- ", labels$session))
  writeLines(summary, file.path(directory, "SUMMARY.md"))
  save_tts_cv_rds(list(cache_key = plan$cache_key, output_sha256 = tts_cv_sha256(directory, classification_output_files(plan))),
                  file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Parse entry-point options. Args: character commandArgs(TRUE), batch logical.
# Returns named options for a verified source, scope, and output directory.
parse_classification_options <- function(arguments, batch) {
  flags <- c("--dry-run", "--rerun")
  values <- c("--source-run", "--output-root", if (batch) "--workers" else "--session-id")
  options <- list(dry_run = FALSE, rerun = FALSE)
  index <- 1L
  while (index <= length(arguments)) {
    argument <- arguments[index]
    if (!argument %in% c(flags, values)) stop("Unknown classification option: ", argument, call. = FALSE)
    name <- gsub("-", "_", substring(argument, 3L))
    if (argument %in% flags) {
      options[[name]] <- TRUE
    } else {
      index <- index + 1L
      if (index > length(arguments) || startsWith(arguments[index], "--")) stop("Missing value for ", argument, call. = FALSE)
      options[[name]] <- arguments[index]
    }
    index <- index + 1L
  }
  if (is.null(options$source_run) || is.null(options$output_root) || (!batch && is.null(options$session_id))) {
    stop("Supply --source-run and --output-root", if (!batch) " and a full --session-id", ".", call. = FALSE)
  }
  options
}

# Print compact CLI evidence. Args: dry-run plan or completed absolute path.
# Returns the original result invisibly; displayed counts are dimensionless.
print_classification_run <- function(result) {
  if (is.list(result)) {
    cat(sprintf("Primary classification dry run: %d sessions, %d workers\n", nrow(result$roster), result$workers))
    if (nrow(result$roster) == 1L) print(result$roster[c("mouse", "session", "session_order")], row.names = FALSE)
  } else cat(result, "\n", sep = "")
  invisible(result)
}

# Single-session CLI. Input: commandArgs(TRUE). Returns plan/path invisibly.
main_tts_session_classification <- function() {
  options <- parse_classification_options(commandArgs(TRUE), batch = FALSE)
  print_classification_run(run_tts_session_classification(options$source_run, options$session_id, options$output_root,
                                                          dry_run = options$dry_run, rerun = options$rerun))
}

if (sys.nframe() == 0L) main_tts_session_classification()
