# Verify a completed criterion source and write session labels.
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
# and output_root paths, session_id character(1), dry_run/rerun/expanded logical
# scalars. Expanded mode adds observed evidence and all seven rules.
# Returns the verified dry-run plan or an absolute completed output directory.
run_tts_session_classification <- function(source_run, session_id, output_root, dry_run = FALSE, rerun = FALSE,
                                           expanded = FALSE, ranked_roster = NULL, rules = NULL, reference = NULL) {
  classification_ids(session_id, "session_id")
  if (length(session_id) != 1L) stop("Specify one full session_id.", call. = FALSE)
  run_classification_request(source_run, output_root, session_id, 1L, dry_run, rerun, expanded,
                             ranked_roster, rules, reference)
}

# Run a scoped classification with the same verified source and label rules.
# Args: paths and flags as above, session_id NULL for whole cohort, workers
# positive integer count or NULL; ranked_roster optionally supplies selected
# owners and their one-based full-history ranks. Expanded runs accept a rule
# registry and one reference definition. Returns a verified plan or completed path.
run_classification_request <- function(source_run, output_root, session_id, workers, dry_run, rerun, expanded = FALSE,
                                       ranked_roster = NULL, rules = NULL, reference = NULL) {
  if (!is.logical(dry_run) || length(dry_run) != 1L || is.na(dry_run) ||
      !is.logical(rerun) || length(rerun) != 1L || is.na(rerun) ||
      !is.logical(expanded) || length(expanded) != 1L || is.na(expanded)) {
    stop("dry_run, rerun and expanded must be logical scalars.", call. = FALSE)
  }
  plan <- plan_classification_request(source_run, output_root, session_id, workers, expanded, ranked_roster,
                                      rules, reference)
  if (dry_run) return(plan)
  if (!rerun) {
    cached <- find_completed_classification(plan)
    if (!is.null(cached)) return(cached)
  }
  directory <- new_classification_directory(plan$output_root)
  started <- proc.time()[["elapsed"]]
  append_tts_cv_log(directory, paste("Started", if (expanded) "expanded" else "primary", "classification with",
                                     plan$workers, "session workers"),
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
      row <- rows[[index]]
      valid <- if (expanded) {
        is.list(row) && is.data.frame(row$session) && nrow(row$session) == 1L &&
          is.data.frame(row$labels) && nrow(row$labels) == nrow(plan$rules)
      } else is.data.frame(row) && nrow(row) == 1L
      if (!valid) {
        stop("Could not classify ", plan$roster$session[index], ": ", as.character(rows[[index]]), call. = FALSE)
      }
    }
    labels <- bind_classification_rows(if (expanded) lapply(rows, `[[`, "labels") else rows)
    sessions <- if (expanded) bind_classification_rows(lapply(rows, `[[`, "session"))
    publish_classification(directory, labels, plan, started, sessions)
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Session classification failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Verify source marker and all recorded table/result bytes, then join and rank.
# Args: source_run absolute path and optional ranked_roster of selected owners
# with full-history positions. Returns roster, aligned support, roster_sha256
# and marker_sha256. Unavailable source paths stay in an explicit ranked roster.
read_classification_source <- function(source_run, ranked_roster = NULL) {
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
  support <- support[support_positions, , drop = FALSE]
  if (!is.null(ranked_roster)) {
    classification_columns(ranked_roster, c("mouse", "session", "session_order"), "ranked classification roster")
    recorded <- rank_tts_classification_roster(ranked_roster[c("mouse", "session")])
    rank <- ranked_roster$session_order
    if (!is.numeric(rank) || any(!is.finite(rank) | rank < 1 | rank > .Machine$integer.max | rank != floor(rank)) ||
        anyDuplicated(data.frame(mouse = recorded$mouse, session_order = rank))) {
      stop("Classification roster requires unique positive full-history ranks per mouse.", call. = FALSE)
    }
    indices <- match(recorded$session, roster$session)
    found <- !is.na(indices)
    if (!identical(recorded$mouse[found], roster$mouse[indices[found]])) {
      stop("Criterion result owners differ from the ranked roster.", call. = FALSE)
    }
    recorded$session_order <- as.integer(rank)
    recorded$result_path <- roster$result_path[indices]
    roster <- recorded
    support <- support[indices, , drop = FALSE]
    support[c("mouse", "session")] <- recorded[c("mouse", "session")]
    rownames(support) <- NULL
  }
  list(roster = roster, support = support,
       roster_sha256 = unname(roster_sha), marker_sha256 = marker_sha)
}

# Select scope after full-roster verification and ranking. Args: source/output
# paths, session_id NULL or character(1), workers count or NULL, expanded
# logical scalar and optional external ranked roster, registry and reference
# as in run_classification_request(). Returns the validated plan and cache key.
plan_classification_request <- function(source_run, output_root, session_id, workers, expanded = FALSE,
                                        ranked_roster = NULL, rules = NULL, reference = NULL) {
  source_run <- absolute_tts_cv_path(source_run, must_exist = TRUE)
  output_root <- absolute_tts_cv_path(output_root)
  source <- read_classification_source(source_run, ranked_roster)
  selected <- if (is.null(session_id)) seq_len(nrow(source$roster)) else which(source$roster$session == session_id)
  if (!length(selected)) stop("Unknown full session_id: ", session_id, call. = FALSE)
  roster <- source$roster[selected, , drop = FALSE]
  support <- source$support[selected, , drop = FALSE]
  scope <- list(type = if (is.null(session_id)) "cohort" else "session",
                sessions = roster[, c("mouse", "session"), drop = FALSE])
  rownames(scope$sessions) <- NULL
  if (!expanded && (!is.null(rules) || !is.null(reference))) {
    stop("Custom rules require expanded classification.", call. = FALSE)
  }
  if (is.null(reference)) reference <- tts_expanded_session_rules()[1L, ]
  reference <- validate_tts_rules(reference)
  if (expanded) {
    rules <- if (is.null(rules)) tts_expanded_session_rules() else validate_tts_rules(rules)
    resolved <- select_tts_rule(rules, reference$rule_id, reference$rule_version)
    if (!identical(resolved, reference)) stop("Reference rule differs from the registry definition.", call. = FALSE)
  }
  rule <- if (expanded) list(id = reference$rule_id, version = reference$rule_version) else tts_primary_session_rule()
  sources <- c(tts_cv_source_names(), "tts_session_classification.R", "run_tts_session_classification.R",
               "run_tts_session_classification_batch.R")
  plot_script <- "plot_tts_session_classification.R"
  if (expanded && file.exists(file.path(.classification_runner_directory, plot_script))) sources <- c(sources, plot_script)
  ranked_sessions <- roster[c("mouse", "session", "session_order")]
  rownames(ranked_sessions) <- NULL
  cache_key <- list(analysis_version = "tts_session_classification_v2", source_run = source_run,
                    source_marker_sha256 = source$marker_sha256, roster_sha256 = source$roster_sha256,
                    source_sha256 = tts_cv_sha256(.classification_runner_directory, sources),
                    rule = rule, scope = scope, ranked_sessions = ranked_sessions, r_version = R.version.string)
  if (expanded) cache_key$expanded_rules <- rules
  list(source_run = source_run, output_root = output_root, roster = roster, support = support,
       scope = scope, rule = rule, expanded = expanded, rules = rules, reference = reference,
       workers = select_tts_cv_workers(length(selected), workers), cache_key = cache_key)
}

# Open one criterion numerical RDS and add the previously recorded roster rank.
# Args: index integer row in the selected plan, plan from above. Returns one
# primary label row or the expanded list of session/labels, with Date and rank.
classify_saved_session <- function(index, plan) {
  roster <- plan$roster[index, , drop = FALSE]
  support <- plan$support[index, , drop = FALSE]
  if (is.na(roster$result_path)) {
    evidence <- cbind(support, B = NA_real_, A = NA_real_, residual_iqr = NA_real_,
                      fit_status = "missing_fit", reason = "No saved fitted criterion evidence.", warnings = "",
                      residual_sd = NA_real_, residual_mad_raw = NA_real_, session_date = roster$session_date,
                      session_order = roster$session_order)
    if (isTRUE(plan$expanded)) {
      return(classify_tts_session_evidence(cbind(evidence, observed_session_tts(numeric())),
                                           plan$rules, plan$reference))
    }
    return(evaluate_tts_rules(evidence, plan$reference))
  }
  saved <- readRDS(roster$result_path)
  if (isTRUE(plan$expanded)) {
    expanded <- classify_tts_session_expanded(saved, support, plan$rules, plan$reference)
    expanded$session$session_date <- expanded$labels$session_date <- roster$session_date
    expanded$session$session_order <- expanded$labels$session_order <- roster$session_order
    return(expanded)
  }
  row <- classify_tts_session(saved, support)
  row$session_date <- roster$session_date
  row$session_order <- roster$session_order
  row
}

# Input: list of per-owner classification tables, possibly with absent fit
# fields. Returns a table in owner order with missing columns filled with NA.
bind_classification_rows <- function(rows) {
  columns <- unique(unlist(lapply(rows, names), use.names = FALSE))
  aligned <- lapply(rows, function(row) {
    for (field in setdiff(columns, names(row))) row[[field]] <- rep(NA, nrow(row))
    row[columns]
  })
  result <- do.call(rbind, aligned)
  rownames(result) <- NULL
  result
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
    if (isTRUE(plan$expanded)) c("sessions.rds", "sessions.csv"),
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

# Save completed label and optional evidence tables, and their provenance.
# Args: directory absolute path, labels data.frame(n_selected * n_rules,p),
# plan, started elapsed seconds, sessions evidence data.frame or NULL.
# Returns NULL. CSV is for reporting and RDS preserves numerical precision.
publish_classification <- function(directory, labels, plan, started, sessions = NULL) {
  key_columns <- c("mouse", "session")
  expected <- plan$scope$sessions
  rule_ids <- if (plan$expanded) plan$rules$rule_id else plan$rule$id
  versions <- if (plan$expanded) plan$rules$rule_version else plan$rule$version
  expanded_keys <- expected[rep(seq_len(nrow(expected)), each = length(rule_ids)), , drop = FALSE]
  rownames(expanded_keys) <- NULL
  if (!identical(labels[, key_columns], expanded_keys) ||
      !identical(labels$rule_id, rep(rule_ids, times = nrow(expected))) ||
      !identical(labels$rule_version, rep(versions, times = nrow(expected))) ||
      !all(labels$label %in% c("criterion-met", "criterion-unmet", "unavailable"))) {
    stop("Classification rows do not match the selected roster and rule keys.", call. = FALSE)
  }
  primary <- labels[labels$rule_id == plan$rule$id & labels$rule_version == plan$rule$version, , drop = FALSE]
  if (!identical(as.integer(primary$session_order), plan$cache_key$ranked_sessions$session_order) ||
      !all(labels$session_order == rep(primary$session_order, each = length(rule_ids)))) {
    stop("Classification ranks differ from the selected full-history positions.", call. = FALSE)
  }
  if (plan$expanded) {
    if (!identical(sessions[key_columns], expected) || !identical(sessions$label, primary$label) ||
        !identical(sessions$session_order, plan$cache_key$ranked_sessions$session_order) ||
        !all(sessions$agreement %in% c("all_met", "all_unmet", "mixed", "unavailable"))) {
      stop("Expanded evidence does not match the primary labels and selected roster.", call. = FALSE)
    }
    write_classification_table(sessions, directory, "sessions", c(key_columns, "label", "agreement"))
  }
  write_classification_table(labels, directory, "labels", c(key_columns, "rule_id", "rule_version", "label"))
  elapsed <- proc.time()[["elapsed"]] - started
  metadata <- list(generator = "run_tts_session_classification", source_run = plan$source_run,
                   source_marker_sha256 = plan$cache_key$source_marker_sha256, roster_sha256 = plan$cache_key$roster_sha256,
                   rule_id = plan$rule$id, rule_version = plan$rule$version, reference_rule = plan$reference,
                   scope = plan$scope,
                   cache_key = plan$cache_key, elapsed_seconds = elapsed, completed_at = Sys.time(),
                   units = c(B = "choices per previous rewarded trial", A = "choices", residual_iqr = "choices"))
  if (plan$expanded) {
    metadata$expanded <- TRUE
    metadata$rules <- plan$rules
    metadata$units <- c(metadata$units, median_tts = "choices", p90_tts = "choices", observed_iqr = "choices",
                        observed_mad_raw = "choices", pct_tts_gt5 = "percent")
  }
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  issues <- labels[labels$label == "unavailable" | (!is.na(labels$warnings) & nzchar(labels$warnings)), , drop = FALSE]
  if (nrow(issues)) append_tts_cv_log(directory, paste(issues$session, issues$label, issues$reason, issues$warnings))
  append_tts_cv_log(directory, sprintf("Validated %d labels after %.2f seconds", nrow(labels), elapsed))
  rule <- plan$reference
  summary <- c(if (plan$expanded) "# Expanded session classification" else "# Primary session classification", "",
               sprintf("Reference rule: %s@%s.", rule$rule_id, rule$rule_version),
               if (plan$expanded) sprintf("The run evaluated %d versioned rule definitions.", nrow(plan$rules)), "",
               sprintf("Across %d sessions, %d met the criterion, %d did not meet it, and %d were unavailable.",
                       nrow(primary), sum(primary$label == "criterion-met"), sum(primary$label == "criterion-unmet"),
                       sum(primary$label == "unavailable")), "",
               sprintf("The rule requires an absolute slope %s %g choices per previous rewarded trial,",
                       if (rule$slope_inclusive) "at most" else "below", rule$abs_slope_limit),
               sprintf("%s at most %g choices, and %s at most %g %s.", rule$location_field, rule$location_limit,
                       rule$spread_field, rule$spread_limit, if (rule$spread_field == "pct_tts_gt5") "percent" else "choices"), "",
               "## Sessions", "", paste0("- ", primary$session))
  writeLines(summary, file.path(directory, "SUMMARY.md"))
  save_tts_cv_rds(list(cache_key = plan$cache_key, output_sha256 = tts_cv_sha256(directory, classification_output_files(plan))),
                  file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Write canonical numeric evidence and a CSV reporting view, then check its keys.
# Args: table data.frame(n,p), directory path, filename stem and character keys.
# Returns invisible NULL or an error if published identities cannot round-trip.
write_classification_table <- function(table, directory, stem, keys) {
  save_tts_cv_rds(table, file.path(directory, paste0(stem, ".rds")))
  path <- file.path(directory, paste0(stem, ".csv"))
  utils::write.csv(table, path, row.names = FALSE)
  reloaded <- read_tts_cv_csv(path, stats::setNames(rep("character", length(keys)), keys))
  if (!identical(reloaded[keys], table[keys])) stop("Saved ", stem, " keys did not round-trip.", call. = FALSE)
  invisible(NULL)
}

# Parse entry-point options. Args: character commandArgs(TRUE), batch logical.
# Returns named options for a verified source, scope, and output directory.
parse_classification_options <- function(arguments, batch) {
  flags <- c("--dry-run", "--rerun", "--expanded")
  values <- c("--source-run", "--output-root", if (batch) "--workers" else "--session-id")
  options <- list(dry_run = FALSE, rerun = FALSE, expanded = FALSE)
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
    cat(sprintf("%s classification dry run: %d sessions, %d workers\n",
                if (result$expanded) "Expanded" else "Primary", nrow(result$roster), result$workers))
    if (nrow(result$roster) == 1L) print(result$roster[c("mouse", "session", "session_order")], row.names = FALSE)
  } else cat(result, "\n", sep = "")
  invisible(result)
}

# Single-session CLI. Input: commandArgs(TRUE). Returns plan/path invisibly.
main_tts_session_classification <- function() {
  options <- parse_classification_options(commandArgs(TRUE), batch = FALSE)
  print_classification_run(run_tts_session_classification(options$source_run, options$session_id, options$output_root,
                                                          dry_run = options$dry_run, rerun = options$rerun,
                                                          expanded = options$expanded))
}

if (sys.nframe() == 0L) main_tts_session_classification()
