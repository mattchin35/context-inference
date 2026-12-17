# Session input reader for the context-switch engagement analysis.
.engagement_runner_file <- NULL
.engagement_runner_frame <- NULL
for (.engagement_runner_frame in rev(sys.frames())) {
  if (!is.null(.engagement_runner_frame$ofile)) {
    .engagement_runner_file <- .engagement_runner_frame$ofile
    break
  }
}
if (is.null(.engagement_runner_file)) {
  .engagement_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.engagement_runner_file)) {
    .engagement_runner_file <- gsub("~+~", " ", .engagement_runner_file, fixed = TRUE)
  }
}
.engagement_runner_dir <- dirname(normalizePath(.engagement_runner_file, mustWork = TRUE))
.engagement_runner_root <- dirname(dirname(.engagement_runner_dir))
source(file.path(.engagement_runner_dir, "run_context_switch_choice_comparison.R"), local = TRUE)
source(file.path(.engagement_runner_dir, "context_switch_engagement.R"), local = TRUE)
source(file.path(.engagement_runner_dir, "context_switch_engagement_summaries.R"), local = TRUE)
rm(.engagement_runner_file, .engagement_runner_frame)

# Args: character paths to a frozen cohort, verified classification, and
# output root, one full session ID, logical flags, exact rule keys and optional
# resolved owner rows. Returns a read-only plan or completed path. Times use seconds.
run_context_switch_engagement <- function(cohort_dir, classification_run, output_root, session_id,
                                          dry_run = FALSE, rerun = FALSE, rule_id = "fitted_primary",
                                          rule_version = "1", resolved_roster = NULL) {
  if (is.null(session_id)) stop("Specify one full session ID.", call. = FALSE)
  run_engagement_request(cohort_dir, classification_run, output_root, session_id, 1L, dry_run, rerun,
                         rule_id, rule_version, resolved_roster)
}

# Args: run paths and flags as above; NULL session_id scopes the frozen roster,
# and workers is a positive integer or NULL. Returns the plan or completed path.
run_engagement_request <- function(cohort_dir, classification_run, output_root, session_id, workers, dry_run, rerun,
                                   rule_id = "fitted_primary", rule_version = "1", resolved_roster = NULL) {
  for (flag in list(dry_run, rerun)) {
    if (!is.logical(flag) || length(flag) != 1L || is.na(flag)) {
      stop("dry_run and rerun must be logical scalars.", call. = FALSE)
    }
  }
  started <- proc.time()[["elapsed"]]
  plan <- plan_engagement_request(cohort_dir, classification_run, output_root, session_id, workers,
                                  rule_id, rule_version, resolved_roster)
  if (dry_run) return(plan)
  if (!rerun) {
    completed <- find_engagement_run(plan)
    if (!is.null(completed)) {
      verify_engagement_plan(plan)
      return(completed)
    }
  }

  directory <- create_engagement_run_directory(plan$output_root)
  append_tts_cv_log(directory, paste("Started", plan$cache_key$version, "with", plan$workers, "session workers"),
                    paste("Frozen cohort", plan$cohort_dir), paste("Classification", plan$classification_run),
                    paste("Sessions", paste(plan$manifest$session, collapse = ", ")))
  tryCatch({
    indices <- which(plan$manifest$unavailable_reason == "")
    run_one <- function(i) {
      tryCatch(collect_engagement_session(plan, i, rerun), error = function(failure) list(error = conditionMessage(failure)))
    }
    if (plan$workers > 1L) {
      results <- parallel::mclapply(indices, run_one, mc.cores = plan$workers, mc.preschedule = FALSE)
    } else results <- lapply(indices, run_one)
    failures <- character()
    for (position in seq_along(indices)) {
      i <- indices[position]
      session <- plan$manifest$session[i]
      result <- results[[position]]
      if (is.null(result) || inherits(result, "try-error") || !is.null(result$error)) {
        reason <- if (is.list(result)) result$error else "Session worker stopped before returning a result."
        failures <- c(failures, paste(session, reason))
        next
      }
      append_tts_cv_log(directory, paste(if (result$index$reused) "Reused" else "Saved", session), result$events)
    }
    if (length(failures)) stop(paste(failures, collapse = "\n"), call. = FALSE)
    publish_engagement_run(directory, plan, results, started, rerun)
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Engagement analysis failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Args: cohort/classifier/output paths, optional session ID, worker count,
# exact rule ID/version and resolved owner paths keyed by mouse and session.
# Returns a read-only plan with scoped frozen inputs, the E0-compatible source
# manifest, verified labels and versioned analysis and session cache identities.
plan_engagement_request <- function(cohort_dir, classification_run, output_root, session_id, workers,
                                    rule_id = "fitted_primary", rule_version = "1", resolved_roster = NULL) {
  cohort_dir <- absolute_tts_cv_path(cohort_dir, must_exist = TRUE)
  frozen_paths <- c("blocks.csv", "audit.csv", "session_paths.csv")
  frozen_sha256 <- tts_cv_sha256(cohort_dir, frozen_paths)
  historical <- basename(cohort_dir) == "sac_tts_2026-11-08_195003_cohort"
  if (historical) {
    verify_tts_cv_historical_pins(frozen_sha256)
  }
  cohort <- read_tts_cv_cohort(cohort_dir)
  roster_path <- file.path(cohort_dir, "session_paths.csv")
  plan <- plan_choice_comparison(classification_run, roster_path, output_root, session_id, rule_id, workers,
                                 rule_version, resolved_roster)
  if (!identical(frozen_sha256, tts_cv_sha256(cohort_dir, frozen_paths))) {
    stop("Frozen cohort inputs changed while planning engagement.", call. = FALSE)
  }
  available <- parallel::detectCores()
  if (is.na(available) || .Platform$OS.type == "windows") available <- 1L
  plan$workers <- min(available, plan$workers)
  plan$cohort_dir <- cohort_dir
  plan$historical <- historical
  plan$audit <- cohort$audit[cohort$audit$session %in% plan$roster$session, ]
  plan$blocks <- cohort$blocks[cohort$blocks$session %in% plan$roster$session, ]

  roster <- plan$roster
  if (anyNA(roster$input_csv) || any(!startsWith(roster$input_csv, "/"))) {
    stop("The frozen roster must provide an absolute input path per session.", call. = FALSE)
  }
  raw <- choice_session_paths(roster, "trial_csv", "_trials.csv")
  detail <- choice_session_paths(roster, "accuracy_detail", "_post_first_correct_accuracy_trials.csv")
  raw_digests <- choice_file_digests(raw)
  if (anyNA(raw_digests)) {
    missing <- is.na(raw_digests)
    stop("Missing engagement trial CSVs:\n", paste(roster$mouse[missing], roster$session[missing],
      raw[missing], collapse = "\n"), call. = FALSE)
  }
  detail_digests <- if (historical) unname(read_engagement_digests(detail))
                    else choice_file_digests(detail)
  reason <- rep("", nrow(roster))
  reason[!roster$session %in% plan$audit$session] <- "no_block_audit"
  reason[is.na(detail_digests) & reason == ""] <- "missing_accuracy_mapping"
  if (!historical) {
    for (i in which(reason == "")) {
      header <- names(utils::read.csv(raw[i], nrows = 0L, check.names = FALSE))
      if (!all(c("start_time", "choice_time") %in% header)) reason[i] <- "missing_timing_columns"
      mapping <- names(utils::read.csv(detail[i], nrows = 0L, check.names = FALSE))
      if (reason[i] == "" && !all(c("cur_trial", "trial_cur_block", "block_ix", "correct_side") %in% mapping)) {
        reason[i] <- "missing_accuracy_mapping_columns"
      }
    }
  }
  label <- plan$labels$label[match(roster$session, plan$labels$session)]
  plan$manifest <- data.frame(roster[c("mouse", "session")], label = label,
                              raw_path = raw, raw_sha256 = raw_digests,
                              mapping_path = detail, mapping_sha256 = detail_digests, unavailable_reason = reason)

  sources <- file.path("src", "Rcode", c("run_context_switch_engagement.R", "run_context_switch_engagement_batch.R",
    "context_switch_engagement.R", "context_switch_engagement_summaries.R", "context_switch_choice_summaries.R",
    "context_switch_paired_inference.R", "run_context_switch_choice_comparison.R", "context_switch_choice_counts.R",
    "tts_session_classification.R", tts_cv_source_names()))
  source_sha256 <- tts_cv_sha256(.engagement_runner_root, sources)
  plan$cache_key <- list(version = "context_switch_engagement_v1", r_version = R.version.string,
                         frozen_sha256 = frozen_sha256, source_sha256 = source_sha256,
                         scope = plan$scope, rule_id = plan$rule_id, rule_version = plan$rule_version, rule = plan$rule,
                         classification_marker_sha256 = plan$classification_marker_sha256, manifest = plan$manifest)
  # Only trial-reading code and session calculations belong in the session key.
  plan$session_identity <- list(version = "engagement_session_v1", r_version = R.version.string,
    calculation_sha256 = source_sha256[[file.path("src", "Rcode", "context_switch_engagement.R")]],
    alignment = lapply(list(read_engagement_trials, read_engagement_csv, engagement_id, read_engagement_manual_flag,
                            choice_session_paths),
                       function(reader) deparse(body(reader), width.cutoff = 500L)))
  plan
}

# Args: unique absolute source paths. Returns a SHA-256 vector named by path,
# or reports missing trials or mapping inputs before any calculations occur.
read_engagement_digests <- function(paths) {
  digests <- choice_file_digests(paths)
  if (anyNA(digests)) stop("Missing engagement input: ", paths[which(is.na(digests))[1L]], call. = FALSE)
  stats::setNames(digests, paths)
}

# Args: validated plan, manifest row index and logical rerun flag. Returns
# the cached or fresh E1 tables, session result index row and log events.
collect_engagement_session <- function(plan, index, rerun) {
  entry <- plan$manifest[index, ]
  owner <- plan$roster[index, ]
  audit <- plan$audit[plan$audit$session == entry$session, , drop = FALSE]
  blocks <- plan$blocks[plan$blocks$session == entry$session, , drop = FALSE]
  key <- c(plan$session_identity, list(mouse = entry$mouse, session = entry$session,
    raw_path = entry$raw_path, raw_sha256 = entry$raw_sha256,
    mapping_path = entry$mapping_path, mapping_sha256 = entry$mapping_sha256,
    historical = plan$historical, audit_ids = sort(audit$block_ix),
    block_sides = stats::setNames(as.character(blocks$side), blocks$block_ix)[order(blocks$block_ix)]))
  processed <- dirname(owner$input_csv)
  directory <- if (dir.exists(processed)) file.path(processed, "context_switch_engagement") else
    file.path(plan$output_root, "engagement_session_cache", owner$session)
  if (!dir.exists(directory)) dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  fingerprint <- tempfile(".engagement_key_", tmpdir = directory)
  on.exit(unlink(fingerprint))
  saveRDS(key, fingerprint)
  key_sha256 <- tts_cv_sha256(directory, basename(fingerprint))[[1L]]
  path <- file.path(directory, paste0(key$version, "_", key_sha256, ".rds"))
  stored <- if (!rerun && file.exists(path)) {
    tryCatch(readRDS(path), error = function(failure) NULL, warning = function(failure) NULL)
  }
  reused <- is.list(stored) && identical(stored$cache_key, key) &&
    all(c("session_selections", "session_counts", "trial_flags") %in% names(stored$tables))
  if (!reused) {
    events <- character()
    tables <- withCallingHandlers({
      owner$trial_csv <- entry$raw_path
      owner$accuracy_detail <- entry$mapping_path
      summarize_engagement_session(read_engagement_trials(owner, audit, blocks, allow_historical_terminal = plan$historical))
    }, message = function(event) {
      events <<- c(events, trimws(conditionMessage(event)))
      invokeRestart("muffleMessage")
    }, warning = function(event) {
      events <<- c(events, paste("Warning", trimws(conditionMessage(event))))
      invokeRestart("muffleWarning")
    })
    if (!identical(unname(read_engagement_digests(c(entry$raw_path, entry$mapping_path))),
                   c(entry$raw_sha256, entry$mapping_sha256))) {
      stop("Session trial inputs changed during computation.", call. = FALSE)
    }
    stored <- list(cache_key = key, tables = tables, events = events)
    save_tts_cv_rds(stored, path)
  }
  result_index <- data.frame(entry[c("mouse", "session")], result_path = path,
                             result_sha256 = tts_cv_sha256(directory, basename(path))[[1L]], reused = reused)
  list(tables = stored$tables, events = stored$events, index = result_index)
}

# Args: analysis output root path. Returns a new absolute timestamped run path
# using a numeric suffix when multiple runs start in the same second.
create_engagement_run_directory <- function(output_root) {
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  stamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  base <- file.path(output_root, paste0("context_switch_engagement_", stamp))
  for (suffix in 0:999) {
    path <- if (suffix) paste0(base, sprintf("_%03d", suffix)) else base
    if (dir.create(path, showWarnings = FALSE)) return(path)
    if (!dir.exists(path)) break
  }
  stop("Could not create an engagement run directory in ", output_root, call. = FALSE)
}

# Args: analysis source SHA-256 hashes keyed by repository-relative path.
# Returns character relative paths required for a completed run.
engagement_run_files <- function(source_hashes) {
  c("session_selections.csv", "session_counts.csv", "mouse_differences.csv", "inference.csv", "support.csv",
    "trial_flags.csv", "session_index.csv", "session_status.csv", "tables.rds", "metadata.rds", "run.log", "SUMMARY.md",
    file.path("scripts", names(source_hashes)))
}

# Args: validated plan. Returns the newest matching completed run directory,
# or NULL if its run inputs, published files or session caches are unavailable.
find_engagement_run <- function(plan) {
  if (!dir.exists(plan$output_root)) return(NULL)
  directories <- rev(sort(list.dirs(plan$output_root, full.names = TRUE, recursive = FALSE)))
  directories <- directories[startsWith(basename(directories), "context_switch_engagement_")]
  files <- engagement_run_files(plan$cache_key$source_sha256)
  for (directory in directories) {
    marker <- tryCatch(readRDS(file.path(directory, "complete.rds")), error = function(failure) NULL,
                       warning = function(failure) NULL)
    if (!is.list(marker) || !identical(marker$cache_key[names(plan$cache_key)], plan$cache_key) ||
        is.null(read_choice_completion(directory, files))) next
    index <- marker$cache_key$session_results
    scored <- plan$manifest[plan$manifest$unavailable_reason == "", ]
    if (!is.data.frame(index) || !all(c("mouse", "session", "result_path", "result_sha256") %in% names(index)) ||
        !identical(index$session, scored$session) || !identical(index$mouse, scored$mouse)) next
    metadata <- tryCatch(readRDS(file.path(directory, "metadata.rds")), error = function(failure) NULL,
                         warning = function(failure) NULL)
    if (!is.list(metadata) || !identical(metadata$cache_key, marker$cache_key)) next
    current <- choice_file_digests(index$result_path)
    if (identical(index$result_sha256, current)) return(directory)
  }
  NULL
}

# Args: validated plan. Returns invisible NULL or fails before publication
# when a frozen input, trial file, classification or source changed mid-run.
verify_engagement_plan <- function(plan) {
  key <- plan$cache_key
  manifest <- plan$manifest
  paths <- c(manifest$raw_path, manifest$mapping_path)
  current <- choice_file_digests(paths)
  expected <- c(manifest$raw_sha256, manifest$mapping_sha256)
  if (!identical(current, expected)) {
    changed <- is.na(current) != is.na(expected) | (!is.na(current) & !is.na(expected) & current != expected)
    stop("Engagement input changed during the run: ", paths[which(changed)[1L]], call. = FALSE)
  }
  if (!identical(tts_cv_sha256(plan$cohort_dir, names(key$frozen_sha256)), key$frozen_sha256) ||
      !identical(tts_cv_sha256(plan$classification_run, "complete.rds")[[1L]], key$classification_marker_sha256) ||
      is.null(read_choice_completion(plan$classification_run, c("labels.rds", "metadata.rds"))) ||
      !identical(tts_cv_sha256(.engagement_runner_root, names(key$source_sha256)), key$source_sha256)) {
    stop("Frozen inputs, classification or calculation code changed during engagement analysis.", call. = FALSE)
  }
  invisible(NULL)
}

# Args: created run directory, validated plan, one result per scoped session,
# elapsed clock start (seconds), and rerun flag. Writes calculation tables,
# provenance and completion marker. Returns invisible NULL.
publish_engagement_run <- function(directory, plan, results, started, rerun) {
  session_tables <- lapply(results, `[[`, "tables")
  tables <- summarize_engagement_cohort(session_tables, plan$labels)
  tables$trial_flags <- if (length(results)) do.call(rbind, lapply(session_tables, `[[`, "trial_flags")) else
    empty_engagement_session_tables()$trial_flags
  tables$session_index <- if (length(results)) do.call(rbind, lapply(results, `[[`, "index")) else
    data.frame(mouse = character(), session = character(), result_path = character(),
               result_sha256 = character(), reused = logical())
  tables$session_status <- plan$manifest[c("mouse", "session", "unavailable_reason")]
  if (!length(results)) {
    tables$inference$unavailable_reason <- paste(sort(unique(plan$manifest$unavailable_reason)), collapse = ";")
  }
  key <- plan$cache_key
  key$session_results <- tables$session_index[c("mouse", "session", "result_path", "result_sha256")]
  source_paths <- names(key$source_sha256)
  targets <- file.path(directory, "scripts", source_paths)
  for (parent in unique(dirname(targets))) dir.create(parent, recursive = TRUE, showWarnings = FALSE)
  if (!all(file.copy(file.path(.engagement_runner_root, source_paths), targets)) ||
      !identical(tts_cv_sha256(file.path(directory, "scripts"), source_paths), key$source_sha256)) {
    stop("Could not archive the planned engagement source files.", call. = FALSE)
  }
  for (name in names(tables)) {
    utils::write.csv(tables[[name]], file.path(directory, paste0(name, ".csv")), row.names = FALSE, na = "")
  }
  save_tts_cv_rds(tables, file.path(directory, "tables.rds"))

  group <- table(factor(plan$labels$label, levels = choice_labels))
  primary <- tables$inference[tables$inference$endpoint == "overall_median", ]
  estimate <- if (primary$n_paired) {
    sprintf("Across %d paired mice, the mean difference in session median choice latency was %.4g seconds (met minus unmet).",
            primary$n_paired, primary$mean_difference_s)
  } else "A paired mouse difference is unavailable for this scope."
  interval <- if (is.finite(primary$ci_lower_s) && is.finite(primary$ci_upper_s)) {
    sprintf("The pointwise 95%% t interval was %.4g to %.4g seconds (Holm-adjusted paired t p = %.4g).",
            primary$ci_lower_s, primary$ci_upper_s, primary$p_t_holm)
  }
  writeLines(c("# Context-switch engagement", "",
               "Compare choice latency within mice between criterion-met and criterion-unmet sessions.",
               sprintf("Included %d sessions (%d met, %d unmet).", sum(group), group[[1L]], group[[2L]]),
               estimate, interval, "", paste0("- ", plan$manifest$session, " (", plan$manifest$label, ")")),
             file.path(directory, "SUMMARY.md"))
  verify_engagement_plan(plan)
  if (!identical(choice_file_digests(key$session_results$result_path), key$session_results$result_sha256)) {
    stop("Engagement session results changed before publication.", call. = FALSE)
  }
  elapsed <- proc.time()[["elapsed"]] - started
  metadata <- list(generator = "run_context_switch_engagement", version = key$version, r_version = R.version.string,
                   scope = plan$scope, cohort_dir = plan$cohort_dir, classification_run = plan$classification_run,
                   rule_id = plan$rule_id, rule_version = plan$rule_version, rule = plan$rule,
                   units = list(latency = "seconds", timestamps = "epoch seconds", trial_counts = "trials",
                                session_counts = "sessions", mouse_counts = "mice"),
                   workers = plan$workers, rerun = rerun, seed = NULL, quantile_type = 7L, signed_rank_zero_tolerance_s = 0,
                   inference_family_sizes = c(primary = 1L, secondary = 6L),
                   elapsed_seconds = elapsed, cache_key = key)
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  append_tts_cv_log(directory, sprintf("Completed engagement analysis after %.2f seconds", elapsed))
  marker <- list(cache_key = key, output_sha256 = tts_cv_sha256(directory, engagement_run_files(key$source_sha256)))
  save_tts_cv_rds(marker, file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Args: trailing command-line arguments and scalar batch flag. Returns a
# named list of paths, worker count (batch only) and boolean runner options.
parse_engagement_cli <- function(arguments, batch) {
  flags <- c("dry_run", "rerun")
  required <- c("cohort_dir", "classification_run", "output_root", if (!batch) "session_id")
  allowed <- c(required, flags, "rule_id", "rule_version", if (batch) "workers")
  options <- list()
  while (length(arguments)) {
    argument <- arguments[1L]
    option <- gsub("-", "_", substring(argument, 3L), fixed = TRUE)
    if (!startsWith(argument, "--") || !option %in% allowed || option %in% names(options)) {
      stop("Unknown or duplicate option ", argument, call. = FALSE)
    }
    arguments <- arguments[-1L]
    if (option %in% flags) {
      options[[option]] <- TRUE
    } else {
      if (!length(arguments) || startsWith(arguments[1L], "--")) stop("Missing value for ", argument, call. = FALSE)
      options[[option]] <- if (option == "workers") suppressWarnings(as.numeric(arguments[1L])) else arguments[1L]
      arguments <- arguments[-1L]
    }
  }
  missing <- setdiff(required, names(options))
  if (length(missing)) stop("Specify ", paste0("--", gsub("_", "-", missing, fixed = TRUE), collapse = ", "), call. = FALSE)
  options
}

# Args: absolute completed path or dry-run plan. Prints the result path or
# writes the E0-compatible manifest to stdout and the plan metadata to stderr.
# Returns the input invisibly.
print_engagement_request <- function(result) {
  if (is.list(result)) {
    message(sprintf("Planned %d engagement sessions with %d workers. Classification marker SHA-256 %s",
                    nrow(result$manifest), result$workers, result$classification_marker_sha256))
    utils::write.csv(result$manifest, stdout(), row.names = FALSE)
  } else cat(result, "\n", sep = "")
  invisible(result)
}

# Args: owner, one roster row with character mouse/session/input_csv; audit,
# all of that owner's original block_ix values; blocks, eligible block_ix/side
# rows for the same owner. Block and trial identifiers are unitless integers.
# Resolved owners can supply trial_csv and accuracy_detail. The runner sets
# allow_historical_terminal only after verifying the historical snapshot;
# direct calls using legacy paths retain their former default.
# Returns: one data.frame of in-scope attempts in raw CSV order, with owner
# keys, cur_trial, frozen block_ix, verified correct_side, raw action/state,
# numeric correct/reward/manual flags and epoch seconds for both timestamps.
# Modern inputs also retain trial_outcome. The owner attribute supplies the
# session keys for an empty attempt table. Reports an error on ambiguous joins.
read_engagement_trials <- function(owner, audit, blocks, allow_historical_terminal =
                                     !any(c("trial_csv", "accuracy_detail") %in% names(owner))) {
  session <- owner$session[[1L]]
  raw <- read_engagement_csv(choice_session_paths(owner, "trial_csv", "_trials.csv"),
                             c("session_ID", "cur_trial", "cur_block", "state", "action",
                               "correct", "reward", "start_time", "choice_time"))
  detail <- read_engagement_csv(choice_session_paths(owner, "accuracy_detail", "_post_first_correct_accuracy_trials.csv"),
                                c("cur_trial", "trial_cur_block", "block_ix", "correct_side"))
  wrong_session <- which(!raw$session_ID %in% session)
  if (length(wrong_session)) {
    stop(session, ": raw session ID disagrees at trial ", raw$cur_trial[wrong_session[1L]], call. = FALSE)
  }
  if ("session" %in% names(detail) && any(!detail$session %in% session)) {
    wrong_session <- which(!detail$session %in% session)[1L]
    stop(session, ": detail session ID disagrees at trial ", detail$cur_trial[wrong_session], call. = FALSE)
  }

  raw_trial <- engagement_id(raw$cur_trial, session, "raw trial")
  detail_trial <- engagement_id(detail$cur_trial, session, "detail trial")
  duplicate <- c(raw_trial[duplicated(raw_trial)], detail_trial[duplicated(detail_trial)])
  unmatched <- c(setdiff(raw_trial, detail_trial), setdiff(detail_trial, raw_trial))
  if (length(duplicate)) stop(session, ": duplicate trial key ", duplicate[1L], call. = FALSE)
  if (length(unmatched)) stop(session, ": unmatched trial key ", unmatched[1L], call. = FALSE)
  detail <- detail[match(raw_trial, detail_trial), , drop = FALSE]

  raw_block <- engagement_id(raw$cur_block, session, "raw block")
  detail_raw_block <- engagement_id(detail$trial_cur_block, session, "detail trial block")
  mapped_block <- engagement_id(detail$block_ix, session, "mapped block")
  disagreement <- which(raw_block != detail_raw_block)
  if (length(disagreement)) {
    stop(session, ": raw and detail block keys disagree at trial ", raw_trial[disagreement[1L]], call. = FALSE)
  }
  mapping <- unique(data.frame(raw_block = raw_block, mapped_block = mapped_block))
  duplicate <- which(duplicated(mapping$raw_block) | duplicated(mapping$mapped_block))
  if (length(duplicate)) {
    row <- duplicate[1L]
    stop(session, ": ambiguous mapping for raw block ", mapping$raw_block[row],
         " or frozen block ", mapping$mapped_block[row], call. = FALSE)
  }

  missing_blocks <- setdiff(audit$block_ix, mapped_block)
  if (length(missing_blocks)) stop(session, ": missing frozen block ", missing_blocks[1L], call. = FALSE)
  extra <- setdiff(mapped_block, audit$block_ix)
  if (length(extra)) {
    terminals <- c("CT016_2026-05-10_170741" = 79L, "CT024_2026-05-25_173624" = 64L,
                   "CT024_2026-06-03_143126" = 54L)
    terminal <- tail(rle(mapped_block)$values, 1L)
    if (!allow_historical_terminal || length(extra) != 1L || !session %in% names(terminals) || extra != terminals[[session]] ||
        extra != terminal || !length(audit$block_ix) || any(extra <= audit$block_ix) ||
        sum(rle(mapped_block)$values == extra) != 1L) {
      stop(session, ": unexpected extra terminal block ", extra[1L], call. = FALSE)
    }
    message(session, ": skipped extra terminal block ", extra)
  }

  in_scope <- mapped_block %in% audit$block_ix
  raw <- raw[in_scope, , drop = FALSE]
  side <- detail$correct_side[in_scope]
  block <- mapped_block[in_scope]
  side_by_block <- unique(data.frame(block_ix = block, side = side))
  invalid_side <- which(!side_by_block$side %in% c("left", "right") | duplicated(side_by_block$block_ix))
  if (length(invalid_side)) {
    stop(session, ": ambiguous correct side for block ", side_by_block$block_ix[invalid_side[1L]], call. = FALSE)
  }
  observed_side <- side_by_block$side[match(blocks$block_ix, side_by_block$block_ix)]
  side_disagreement <- which(is.na(observed_side) | observed_side != as.character(blocks$side))
  if (length(side_disagreement)) {
    stop(session, ": correct side disagrees with frozen block ", blocks$block_ix[side_disagreement[1L]], call. = FALSE)
  }

  manual <- read_engagement_manual_flag(raw)
  trials <- data.frame(
    mouse = rep(owner$mouse[[1L]], nrow(raw)), session = rep(session, nrow(raw)),
    cur_trial = raw_trial[in_scope], block_ix = block, correct_side = side,
    action = raw$action, state = raw$state, correct = suppressWarnings(as.numeric(raw$correct)),
    reward = suppressWarnings(as.numeric(raw$reward)), experimenter_reward_given = manual,
    start_time = suppressWarnings(as.numeric(raw$start_time)), choice_time = suppressWarnings(as.numeric(raw$choice_time))
  )
  if ("trial_outcome" %in% names(raw)) trials$trial_outcome <- raw$trial_outcome
  attr(trials, "owner") <- owner[c("mouse", "session")]
  trials
}

# Args: character path to one session CSV and required column names. Returns
# raw text columns in file order with legacy missing markers converted to NA.
read_engagement_csv <- function(path, required) {
  rows <- utils::read.csv(path, colClasses = "character", na.strings = c("", "NA", "None", "NaN", "nan"))
  missing_columns <- setdiff(required, names(rows))
  if (length(missing_columns)) {
    stop(basename(path), ": missing columns ", paste(missing_columns, collapse = ", "), call. = FALSE)
  }
  rows
}

# Args: one text column of trial or block IDs and the diagnostic session and
# key labels. Returns nonnegative, unitless integer IDs or a key-specific error.
engagement_id <- function(values, session, key) {
  ids <- suppressWarnings(as.numeric(values))
  bad <- which(!is.finite(ids) | ids < 0 | ids > .Machine$integer.max | ids != floor(ids))
  if (length(bad)) stop(session, ": invalid ", key, " key ", values[bad[1L]], call. = FALSE)
  as.integer(ids)
}

# Args: raw trial frame (text columns). Returns one numeric manual flag per
# attempt, with NA where neither alias confirms a value or both disagree.
read_engagement_manual_flag <- function(raw) {
  modern <- "experimenter_reward_given" %in% names(raw)
  legacy <- "give_reward" %in% names(raw)
  if (!modern && !legacy) return(rep(NA_real_, nrow(raw)))
  if (!modern) return(suppressWarnings(as.numeric(raw$give_reward)))
  flags <- suppressWarnings(as.numeric(raw$experimenter_reward_given))
  if (legacy) {
    old_flags <- suppressWarnings(as.numeric(raw$give_reward))
    conflict <- xor(is.na(flags), is.na(old_flags)) | (!is.na(flags) & !is.na(old_flags) & flags != old_flags)
    flags[conflict] <- NA_real_
  }
  flags
}

if (sys.nframe() == 0L) {
  print_engagement_request(do.call(run_context_switch_engagement, parse_engagement_cli(commandArgs(TRUE), batch = FALSE)))
}
