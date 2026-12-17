# Args: module with tts_cv_sha256(), fixture directory, cohort path, roster and
# one criterion label per roster row. Returns a verified classification path.
write_engagement_classifier_fixture <- function(module, path, cohort_dir, roster, labels) {
  stopifnot(dir.create(path))
  scope <- list(type = "cohort", sessions = roster[c("mouse", "session")])
  label_table <- transform(scope$sessions, rule_id = "fitted_primary", rule_version = "1", label = labels)
  key <- list(scope = scope, labels = labels)
  saveRDS(label_table, file.path(path, "labels.rds"))
  saveRDS(list(cache_key = key, roster_sha256 = module$tts_cv_sha256(cohort_dir, "session_paths.csv")[[1L]],
               scope = scope, rule_id = "fitted_primary", rule_version = "1"), file.path(path, "metadata.rds"))
  digests <- module$tts_cv_sha256(path, c("labels.rds", "metadata.rds"))
  saveRDS(list(cache_key = key, output_sha256 = digests), file.path(path, "complete.rds"))
  path
}

# Args: module with the cohort reader and SHA-256 helper, and absolute writable
# scratch directory. Returns real-shaped synthetic session paths, frozen cohort,
# verified labels and one known pilot ID. Times are epoch seconds; counts unitless.
make_engagement_runner_fixture <- function(module, scratch) {
  mouse <- rep(c("CT990", "CT991"), each = 2L)
  roster <- data.frame(mouse = mouse, session = paste0(mouse, "_2026-06-", rep(10:11, 2L), "_143852"),
                       input_csv = NA_character_)
  cohort_dir <- file.path(scratch, "synthetic frozen cohort")
  stopifnot(dir.create(cohort_dir))
  audits <- blocks <- vector("list", nrow(roster))
  raw_paths <- mapping_paths <- character(nrow(roster))
  for (i in seq_len(nrow(roster))) {
    directory <- file.path(scratch, roster$session[i], "processed")
    stopifnot(dir.create(directory, recursive = TRUE))
    stem <- file.path(directory, roster$session[i])
    roster$input_csv[i] <- paste0(stem, "_block_performance.csv")
    key <- roster[i, c("mouse", "session")]
    audits[[i]] <- data.frame(mouse = key$mouse, session = key$session, block_ix = 0:1,
                              row_id = paste(key$mouse, key$session, 0:1, sep = "::"),
                              is_first_block = c(TRUE, FALSE), included = c(FALSE, TRUE),
                              exclusion_reason = c("first_block", ""))
    blocks[[i]] <- transform(audits[[i]][2L, c("mouse", "session", "block_ix", "row_id", "is_first_block")],
                             side = "left", tts = 0, nrew = 2)
    utils::write.csv(blocks[[i]], roster$input_csv[i], row.names = FALSE)

    side <- rep(c("right", "left"), c(4L, 8L))
    cur_trial <- 0:11
    action <- c("0", "0", "1", "0", "1", "1", "0", "1", "0", "no_choice", "None", "1")
    start <- 1700000000 + 30 * cur_trial
    elapsed <- c(1, 3, 4, 5, 2, 6, 7, 8, 9, NA, NA, 10) * c(1, 2, 1.25, 3)[i]
    if (i %in% c(1L, 3L)) elapsed[12L] <- NA_real_
    correct <- ifelse(action %in% c("0", "1"), as.integer(action == as.integer(side == "left")), NA_integer_)
    raw <- data.frame(session_ID = key$session, cur_trial = cur_trial, cur_block = rep(0:1, c(4L, 8L)),
                      action = action, state = paste0(side, "_patch"), correct = correct,
                      reward = c(1, 0, 0, 1, 1, 0, 0, 1, 0, 1, NA, 1), start_time = start,
                      choice_time = start + elapsed)
    manual <- as.integer(action == "no_choice")
    if (i == 3L) {
      raw$give_reward <- manual
    } else {
      raw$experimenter_reward_given <- manual
      raw$trial_outcome <- ifelse(action == "None", "unknown", ifelse(manual == 1L, "manual_reward", "choice"))
    }
    detail <- data.frame(cur_trial = cur_trial, block_ix = raw$cur_block, trial_cur_block = raw$cur_block,
                         correct_side = side, correct = ifelse(correct %in% 1L, "True", "None"))
    raw_paths[i] <- paste0(stem, "_trials.csv")
    mapping_paths[i] <- paste0(stem, "_post_first_correct_accuracy_trials.csv")
    utils::write.csv(raw, raw_paths[i], row.names = FALSE, na = "None")
    utils::write.csv(detail[rev(seq_len(nrow(detail))), ], mapping_paths[i], row.names = FALSE)
  }
  utils::write.csv(do.call(rbind, blocks), file.path(cohort_dir, "blocks.csv"), row.names = FALSE)
  utils::write.csv(do.call(rbind, audits), file.path(cohort_dir, "audit.csv"), row.names = FALSE)
  utils::write.csv(roster[c(4L, 2L, 1L, 3L), ], file.path(cohort_dir, "session_paths.csv"), row.names = FALSE)
  labels <- rep(c("criterion-met", "criterion-unmet"), 2L)
  classification <- write_engagement_classifier_fixture(module, file.path(scratch, "synthetic classification"),
                                                          cohort_dir, roster, labels)
  list(cohort_dir = cohort_dir, classification_run = classification, roster = roster, labels = labels,
       raw_paths = raw_paths, mapping_paths = mapping_paths, pilot_id = roster$session[1L])
}

# Args: checkout-relative R script, fixture paths, absolute output root and
# optional CLI options (character vector). Returns the CLI's output or fails
# with the combined output if Rscript reports an error.
invoke_engagement_cli <- function(script, fixture, output_root, options = character()) {
  args <- c("--vanilla", normalizePath(script, mustWork = TRUE), "--cohort-dir", fixture$cohort_dir,
            "--classification-run", fixture$classification_run, "--output-root", output_root, options)
  output <- system2(file.path(R.home("bin"), "Rscript"), shQuote(args), stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(output, "status"))) stop(paste(output, collapse = "\n"), call. = FALSE)
  output
}

# Args: real runner module, fixture paths and writable scratch directory.
# Returns invisible NULL after validating read-only single and batch plans.
test_engagement_dry_run <- function(module, fixture, scratch) {
  output <- file.path(scratch, "dry run creates no directories")
  before <- list.files(scratch, recursive = TRUE, all.files = TRUE, include.dirs = TRUE)
  cli_pilot <- invoke_engagement_cli("src/Rcode/run_context_switch_engagement.R", fixture, output,
                                     c("--session-id", fixture$pilot_id, "--dry-run"))
  cli_cohort <- invoke_engagement_cli("src/Rcode/run_context_switch_engagement_batch.R", fixture, output,
                                      c("--workers", "2", "--dry-run"))
  pilot <- module$run_context_switch_engagement(fixture$cohort_dir, fixture$classification_run, output,
                                                 session_id = fixture$pilot_id, dry_run = TRUE)
  cohort <- module$run_context_switch_engagement_batch(fixture$cohort_dir, fixture$classification_run, output,
                                                        workers = 2L, dry_run = TRUE)
  after <- list.files(scratch, recursive = TRUE, all.files = TRUE, include.dirs = TRUE)
  manifest <- cohort$manifest[match(fixture$roster$session, cohort$manifest$session), ]
  stopifnot(any(grepl(fixture$pilot_id, cli_pilot, fixed = TRUE)),
            all(vapply(fixture$roster$session, function(id) any(grepl(id, cli_cohort, fixed = TRUE)), logical(1))),
            identical(before, after), !file.exists(output),
            identical(pilot$scope$sessions$session, fixture$pilot_id), pilot$workers == 1L,
            setequal(cohort$scope$sessions$session, fixture$roster$session), cohort$workers == 2L,
            nrow(cohort$manifest) == nrow(fixture$roster), identical(manifest$label, fixture$labels),
            identical(manifest$raw_path, fixture$raw_paths), identical(manifest$mapping_path, fixture$mapping_paths),
            all(grepl("^[a-f0-9]{64}$", c(manifest$raw_sha256, manifest$mapping_sha256,
                                         cohort$classification_marker_sha256))))
  invisible(NULL)
}

# Args: runner module and completed path. Returns the six published calculation
# and audit tables, session cache index and metadata, after verifying provenance.
read_engagement_fixture_run <- function(module, directory) {
  tables <- c("session_selections", "session_counts", "mouse_differences", "inference", "support", "trial_flags")
  csv <- paste0(tables, ".csv")
  archived <- file.path("scripts", "src", "Rcode", c("context_switch_engagement.R",
                        "context_switch_engagement_summaries.R", "run_context_switch_engagement.R",
                        "run_context_switch_engagement_batch.R"))
  required <- c(csv, "session_index.csv", "metadata.rds", "run.log", "SUMMARY.md", archived)
  stopifnot(dir.exists(directory), grepl("[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}", basename(directory)),
            all(file.exists(file.path(directory, c(required, "complete.rds")))))
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  complete <- readRDS(file.path(directory, "complete.rds"))
  manifest <- metadata$cache_key$manifest
  stopifnot(identical(metadata$cache_key, complete$cache_key),
            identical(metadata$r_version, R.version.string), identical(metadata$units[["latency"]], "seconds"),
            setequal(manifest$session, metadata$scope$sessions$session),
            all(c("mouse", "session", "label", "raw_path", "raw_sha256", "mapping_path", "mapping_sha256") %in%
                  names(manifest)),
            all(required %in% names(complete$output_sha256)),
            identical(complete$output_sha256[required], module$tts_cv_sha256(directory, required)))
  index <- utils::read.csv(file.path(directory, "session_index.csv"))
  stopifnot(setequal(index$session, metadata$scope$sessions$session), all(file.exists(index$result_path)),
            all(basename(dirname(index$result_path)) == "context_switch_engagement"),
            all(basename(dirname(dirname(index$result_path))) == "processed"))
  for (i in seq_len(nrow(index))) {
    path <- index$result_path[i]
    stopifnot(identical(index$result_sha256[i], module$tts_cv_sha256(dirname(path), basename(path))[[1L]]))
  }
  data <- lapply(file.path(directory, csv), utils::read.csv)
  names(data) <- tables
  list(tables = data, index = index, metadata = metadata)
}

# Args: runner module, synthetic fixture and output root. Runs the pilot via
# the public CLI and checks its known estimates. Returns completed path/tables.
run_engagement_fixture_pilot <- function(module, fixture, output_root) {
  invoke_engagement_cli("src/Rcode/run_context_switch_engagement.R", fixture, output_root,
                        c("--session-id", fixture$pilot_id))
  directory <- list.dirs(output_root, recursive = FALSE, full.names = TRUE)
  stopifnot(length(directory) == 1L)
  pilot <- read_engagement_fixture_run(module, directory)
  tables <- pilot$tables
  overall <- tables$session_selections[tables$session_selections$selection == "all_choices", ]
  stopifnot(nrow(tables$session_counts) == 1L, tables$session_counts$session == fixture$pilot_id,
            tables$session_counts$n_attempts == 12L, tables$session_counts$n_manual_reward == 1L,
            tables$session_counts$n_uncoded == 1L, tables$session_counts$n_no_choice == 1L,
            tables$session_counts$n_incomplete == 1L, tables$session_counts$post_omission_minus_reward_s == -0.5,
            nrow(tables$session_selections) == 9L, nrow(overall) == 1L,
            overall$n_timed == 9L, overall$median_s == 5, overall$iqr_s == 4,
            nrow(tables$inference) == 7L, all(tables$inference$n_paired == 0L),
            nrow(tables$trial_flags) == 1L, tables$trial_flags$cur_trial == 11L,
            tables$trial_flags$session == fixture$pilot_id, !pilot$index$reused)
  list(directory = directory, run = pilot)
}

# Args: module, synthetic cohort and scratch output directory. Returns invisible
# NULL after checking cache reuse across single/serial/parallel execution,
# publication after interruption, a changed raw input and same-total label swap.
test_engagement_run_reuse <- function(module, fixture, scratch) {
  cohort_dir <- fixture$cohort_dir
  classification <- fixture$classification_run
  batch <- module$run_context_switch_engagement_batch
  output <- file.path(scratch, "engagement runs")
  pilot <- run_engagement_fixture_pilot(module, fixture, output)
  stopifnot(identical(module$run_context_switch_engagement(cohort_dir, classification, output, fixture$pilot_id),
                      pilot$directory))
  serial_path <- batch(cohort_dir, classification, output, workers = 1L)
  serial <- read_engagement_fixture_run(module, serial_path)
  stopifnot(identical(serial$index$session[serial$index$reused], fixture$pilot_id),
            nrow(serial$tables$session_counts) == 4L, nrow(serial$tables$session_selections) == 36L,
            nrow(serial$tables$inference) == 7L, all(serial$tables$inference$n_paired == 2L),
            nrow(serial$tables$trial_flags) == 2L, all(serial$tables$trial_flags$cur_trial == 11L),
            setequal(serial$tables$trial_flags$session, fixture$roster$session[c(1L, 3L)]))
  flags <- serial$tables$trial_flags[serial$tables$trial_flags$session == fixture$pilot_id, ]
  stopifnot(identical(unname(as.list(flags)), unname(as.list(pilot$run$tables$trial_flags))))

  parallel_root <- file.path(scratch, "parallel fresh analysis")
  invoke_engagement_cli("src/Rcode/run_context_switch_engagement_batch.R", fixture, parallel_root,
                        c("--workers", "2", "--rerun"))
  parallel_path <- list.dirs(parallel_root, recursive = FALSE, full.names = TRUE)
  stopifnot(length(parallel_path) == 1L)
  parallel <- read_engagement_fixture_run(module, parallel_path)
  stopifnot(identical(serial$tables, parallel$tables), !any(parallel$index$reused))

  stopifnot(unlink(file.path(serial_path, "complete.rds")) == 0L)
  recovered_path <- batch(cohort_dir, classification, output, workers = 1L)
  recovered <- read_engagement_fixture_run(module, recovered_path)
  stopifnot(identical(serial$tables, recovered$tables), all(recovered$index$reused),
            identical(batch(cohort_dir, classification, output, workers = 1L), recovered_path))

  changed_id <- fixture$roster$session[2L]
  raw <- utils::read.csv(fixture$raw_paths[2L], na.strings = "None")
  raw$choice_time[2L] <- NA_real_
  utils::write.csv(raw, fixture$raw_paths[2L], row.names = FALSE, na = "None")
  changed_path <- batch(cohort_dir, classification, output, workers = 1L)
  changed <- read_engagement_fixture_run(module, changed_path)
  flags <- changed$tables$trial_flags
  old <- recovered$index[match(changed$index$session, recovered$index$session), ]
  stopifnot(!identical(changed_path, recovered_path), identical(changed$index$session[!changed$index$reused], changed_id),
            identical(old$result_sha256 != changed$index$result_sha256, changed$index$session == changed_id),
            nrow(flags) == 3L, identical(as.integer(flags$cur_trial[flags$session == changed_id]), 1L),
            identical(read_engagement_fixture_run(module, recovered_path)$tables, recovered$tables))

  swapped_labels <- fixture$labels[c(2L, 1L, 3L, 4L)]
  swapped_class <- write_engagement_classifier_fixture(module, file.path(scratch, "swapped label classification"),
                                                       cohort_dir, fixture$roster, swapped_labels)
  swapped_path <- batch(cohort_dir, swapped_class, output, workers = 1L)
  swapped <- read_engagement_fixture_run(module, swapped_path)
  updated_counts <- swapped$tables$session_counts
  before <- changed$tables$mouse_differences
  after <- swapped$tables$mouse_differences
  is_primary <- before$endpoint == "overall_median"
  stopifnot(!identical(changed_path, swapped_path), all(swapped$index$reused),
            identical(swapped$index$result_sha256, changed$index$result_sha256),
            identical(swapped$tables$trial_flags, changed$tables$trial_flags),
            identical(table(updated_counts$label), table(changed$tables$session_counts$label)),
            identical(updated_counts$label[match(fixture$roster$session, updated_counts$session)], swapped_labels),
            all(after$difference_s[is_primary] == before$difference_s[is_primary] * ifelse(before$mouse[is_primary] == "CT990", -1, 1)))

  no_flags_path <- module$run_context_switch_engagement(cohort_dir, classification, output, fixture$roster$session[4L])
  no_flags <- read_engagement_fixture_run(module, no_flags_path)$tables$trial_flags
  stopifnot(nrow(no_flags) == 0L, identical(names(no_flags), c("mouse", "session", "cur_trial", "reason")))
  invisible(NULL)
}

# Args: engagement module and scratch directory. Moves raw/mapping inputs
# away from the processed block CSV and tests seconds, flags and reuse.
test_engagement_resolved_sources <- function(module, scratch) {
  fixture_dir <- file.path(scratch, "resolved source fixture")
  stopifnot(dir.create(fixture_dir))
  fixture <- make_engagement_runner_fixture(module, fixture_dir)
  archive <- file.path(fixture_dir, "raw archive")
  generated <- file.path(fixture_dir, "versioned mapping")
  stopifnot(dir.create(archive), dir.create(generated))
  roster <- fixture$roster
  roster$trial_csv <- file.path(archive, paste0(roster$session, ".csv"))
  roster$accuracy_detail <- file.path(generated, paste0(roster$session, ".csv"))
  stopifnot(all(file.rename(fixture$raw_paths, roster$trial_csv)),
            all(file.rename(fixture$mapping_paths, roster$accuracy_detail)))
  utils::write.csv(roster, file.path(fixture$cohort_dir, "session_paths.csv"), row.names = FALSE)
  classification <- write_engagement_classifier_fixture(module, file.path(fixture_dir, "updated classification"),
                                                        fixture$cohort_dir, roster, fixture$labels)
  output <- file.path(fixture_dir, "engagement")
  plan <- module$plan_engagement_request(fixture$cohort_dir, classification, output, fixture$pilot_id, 1L)
  stopifnot(identical(plan$manifest$raw_path, roster$trial_csv[1L]),
            identical(plan$manifest$mapping_path, roster$accuracy_detail[1L]),
            identical(plan$manifest$raw_sha256, module$choice_file_digests(roster$trial_csv[1L])),
            identical(plan$manifest$mapping_sha256, module$choice_file_digests(roster$accuracy_detail[1L])))
  fresh <- module$collect_engagement_session(plan, 1L, rerun = FALSE)
  reused <- module$collect_engagement_session(plan, 1L, rerun = FALSE)
  flags <- fresh$tables$trial_flags
  overall <- subset(fresh$tables$session_selections, selection == "all_choices")
  stopifnot(!fresh$index$reused, reused$index$reused, identical(reused$tables, fresh$tables),
            overall$n_timed == 9L, overall$median_s == 5, nrow(flags) == 1L,
            flags$cur_trial == 11L, nzchar(flags$reason),
            identical(list.files(archive), sort(basename(roster$trial_csv))),
            identical(list.files(generated), sort(basename(roster$accuracy_detail))))

  # A mapping with the same owners and timed events can still misidentify a
  # frozen block. A new mapping digest must invalidate the previous result.
  detail <- utils::read.csv(roster$accuracy_detail[1L])
  detail$correct_side[detail$block_ix == 1L] <- "right"
  utils::write.csv(detail, roster$accuracy_detail[1L], row.names = FALSE)
  updated <- module$plan_engagement_request(fixture$cohort_dir, classification, output, fixture$pilot_id, 1L)
  stopifnot(updated$manifest$mapping_sha256 != plan$manifest$mapping_sha256)
  error <- tryCatch(module$collect_engagement_session(updated, 1L, rerun = FALSE), error = identity)
  stopifnot(inherits(error, "error"), grepl("correct side disagrees", conditionMessage(error)))
}

# Inputs: runner environment and writable scratch path. Checks that a measured
# session survives an unavailable alternate label and that a cohort with
# present trials but no block mapping retains all seven planned endpoints.
test_engagement_versioned_unavailable <- function(module, scratch) {
  directory <- file.path(scratch, "versioned engagement fixture")
  dir.create(directory)
  fixture <- make_engagement_runner_fixture(module, directory)
  rule_env <- new.env()
  source("src/Rcode/tts_session_classification.R", local = rule_env)
  rules <- rule_env$tts_expanded_session_rules()
  alternative <- transform(rules[2L, ], rule_version = "2", spread_limit = 3.5)
  class_dir <- fixture$classification_run
  metadata <- readRDS(file.path(class_dir, "metadata.rds"))
  metadata$rules <- rbind(rules, alternative)
  metadata$reference_rule <- rules[1L, ]
  labels <- readRDS(file.path(class_dir, "labels.rds"))
  selected <- transform(labels, rule_id = alternative$rule_id, rule_version = "2")
  selected$label[1L] <- "unavailable"
  saveRDS(metadata, file.path(class_dir, "metadata.rds"))
  saveRDS(rbind(labels, selected), file.path(class_dir, "labels.rds"))
  files <- c("metadata.rds", "labels.rds")
  saveRDS(list(cache_key = metadata$cache_key, output_sha256 = module$tts_cv_sha256(class_dir, files)),
          file.path(class_dir, "complete.rds"))
  output <- file.path(directory, "versioned latency output")
  roster <- transform(fixture$roster, trial_csv = fixture$raw_paths, accuracy_detail = fixture$mapping_paths)
  pilot <- module$run_context_switch_engagement(fixture$cohort_dir, class_dir, output, fixture$pilot_id,
    rule_id = alternative$rule_id, rule_version = "2", resolved_roster = roster[4:1, ])
  measured <- read.csv(file.path(pilot, "session_selections.csv"))
  stopifnot(nrow(measured) == 9L, all(measured$label == "unavailable"), any(measured$n_timed > 0L))

  roster$accuracy_detail <- file.path(directory, paste0(roster$session, "_missing_mapping.csv"))
  completed <- module$run_context_switch_engagement_batch(fixture$cohort_dir, class_dir, output, workers = 1L,
    rule_id = alternative$rule_id, rule_version = "2", resolved_roster = roster)
  saved <- readRDS(file.path(completed, "metadata.rds"))
  inference <- read.csv(file.path(completed, "inference.csv"))
  manifest <- saved$cache_key$manifest
  stopifnot(identical(as.list(saved$rule), as.list(alternative)), saved$rule_version == "2",
            setequal(saved$scope$sessions$session, roster$session),
            nrow(inference) == 7L, sum(inference$family == "primary") == 1L,
            sum(inference$family == "secondary") == 6L, all(inference$n_paired == 0L),
            all(is.na(inference$mean_difference_s)), all(nzchar(inference$t_reason)),
            all(file.exists(manifest$raw_path)), all(nzchar(manifest$unavailable_reason)))
}

# Run only as a standalone test so the fixture writer can also be sourced by
# the orchestrator to save the synthetic pilot and cohort for report checks.
if (sys.nframe() == 0L) {
  implementation <- c("src/Rcode/run_context_switch_engagement.R", "src/Rcode/run_context_switch_engagement_batch.R")
  if (any(!file.exists(implementation))) stop("Missing engagement runner implementation.", call. = FALSE)
  module <- new.env(parent = globalenv())
  source(implementation[2L], local = module)
  if (!is.function(module$run_context_switch_engagement_batch) || !is.function(module$run_context_switch_engagement)) {
    stop("Missing engagement runner implementation.", call. = FALSE)
  }
  scratch <- tempfile("context_switch_engagement_runner_", tmpdir = ".cache")
  stopifnot(dir.create(scratch))
  tryCatch({
    scratch <- normalizePath(scratch)
    fixture <- make_engagement_runner_fixture(module, scratch)
    test_engagement_versioned_unavailable(module, scratch)
    test_engagement_dry_run(module, fixture, scratch)
    test_engagement_run_reuse(module, fixture, scratch)
    test_engagement_resolved_sources(module, scratch)
  }, finally = unlink(scratch, recursive = TRUE))
  cat("All engagement runner tests passed.\n")
}
