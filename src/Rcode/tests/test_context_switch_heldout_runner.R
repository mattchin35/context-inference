# End-to-end synthetic coverage of the held-out runners and saved provenance.

# Inputs: producer-shaped trial detail for one outcome and path prefix.
# Writes the trial CSV and a whole-session summary CSV with verified zero
# cells. Choice positions, successes and block counts are dimensionless.
write_heldout_fixture_detail <- function(detail, prefix, persistence) {
  side <- if (persistence) "switch_direction" else "correct_side"
  position <- if (persistence) "choice_trial_after_switch" else "choice_trial_after_first_correct"
  success <- if (persistence) "stay" else "correct"
  groups <- if (persistence) c("combined", "L_to_R", "R_to_L") else c("combined", "left", "right")
  window <- if (persistence) 1:6 else 0:4
  cells <- expand.grid(position = window, stratum = groups, stringsAsFactors = FALSE)
  included <- detail[detail$include_trial_in_session_metric, ]
  cells$blocks <- integer(nrow(cells))
  cells$successes <- integer(nrow(cells))
  for (index in seq_len(nrow(cells))) {
    rows <- included[[position]] == cells$position[index] &
      (cells$stratum[index] == "combined" | included[[side]] == cells$stratum[index])
    cells$blocks[index] <- sum(rows)
    cells$successes[index] <- sum(rows & as.logical(included[[success]]))
  }
  names(cells) <- c(position, if (persistence) "switch_group" else "correct_group", "n_blocks",
                    if (persistence) "n_stay" else "n_correct")
  utils::write.csv(detail, paste0(prefix, "_trials.csv"), row.names = FALSE)
  utils::write.csv(cells, paste0(prefix, "_summary.csv"), row.names = FALSE)
}

# Inputs: module with the existing choice runner and a writable scratch path.
# Returns paths to frozen CSVs, completed whole-session reference, and each
# accuracy detail. Scope is four sessions with out-of-order roster rows.
make_heldout_runner_fixture <- function(module, scratch) {
  roster <- data.frame(mouse = rep(c("CT990", "CT991"), each = 2L),
                       session = paste0(rep(c("CT990", "CT991"), each = 2L), "_2026-06-",
                                        rep(c("10", "11"), 2L), "_143852"),
                       input_csv = NA_character_)
  cohort_dir <- file.path(scratch, "frozen cohort")
  dir.create(cohort_dir)
  audits <- blocks <- vector("list", nrow(roster))
  detail_paths <- character(nrow(roster))
  total_blocks <- 24L
  positions <- seq_len(total_blocks)
  sides <- ifelse(positions %% 2L == 0L, "left", "right")
  for (index in seq_len(nrow(roster))) {
    folder <- file.path(scratch, roster$session[index], "processed trials")
    dir.create(folder, recursive = TRUE)
    prefix <- file.path(folder, roster$session[index])
    roster$input_csv[index] <- paste0(prefix, "_block_performance.csv")
    writeLines("Dummy live block source. All TTS values are in the frozen cohort.", roster$input_csv[index])
    key <- roster[index, c("mouse", "session")]
    audit <- transform(key[rep(1L, total_blocks), ], block_ix = positions * 2L)
    audit$row_id <- with(audit, paste(mouse, session, block_ix, sep = "::"))
    audit$is_first_block <- positions == 1L
    audit$included <- !audit$is_first_block & positions != total_blocks
    audit$exclusion_reason <- ifelse(audit$is_first_block, "first_block",
                                     ifelse(audit$included, "", "invalid_tts"))
    nrew <- (2L * positions + positions %/% 2L) %% 7L
    blocks[[index]] <- transform(audit[audit$included, c("mouse", "session", "block_ix", "row_id", "is_first_block")],
      tts = (if (index %% 2L) 2 else 7) + 0.15 * nrew[audit$included] + 0.18 * cos(positions[audit$included]),
      nrew = nrew[audit$included], side = sides[audit$included])
    audits[[index]] <- audit

    switched <- positions[-1L]
    last <- 2L + (switched + index) %% 5L
    post_switch_choice <- sequence(last)
    p_rows <- rep(switched, last)
    persistence <- data.frame(block_ix = audit$block_ix[p_rows], previous_context_side = sides[p_rows - 1L],
      current_context_side = sides[p_rows], switch_direction = ifelse(sides[p_rows] == "right", "L_to_R", "R_to_L"),
      choice_trial_after_switch = post_switch_choice, stay = post_switch_choice < rep(last, last),
      include_block_in_session_metric = TRUE, include_trial_in_session_metric = TRUE, exclusion_reason = "None")
    accuracy <- expand.grid(choice_trial_after_first_correct = 0:4, block = positions)
    accuracy <- transform(accuracy, block_ix = audit$block_ix[block], correct_side = sides[block],
      correct = choice_trial_after_first_correct == 0L |
        (block + choice_trial_after_first_correct) %% 4L < (if (index %% 2L) 3L else 2L),
      include_block_in_session_metric = TRUE, include_trial_in_session_metric = TRUE, exclusion_reason = "None")
    accuracy$block <- NULL
    write_heldout_fixture_detail(persistence, paste0(prefix, "_switch_persistence"), persistence = TRUE)
    write_heldout_fixture_detail(accuracy, paste0(prefix, "_post_first_correct_accuracy"), persistence = FALSE)
    detail_paths[index] <- paste0(prefix, "_post_first_correct_accuracy_trials.csv")
  }
  utils::write.csv(do.call(rbind, blocks), file.path(cohort_dir, "blocks.csv"), row.names = FALSE)
  utils::write.csv(do.call(rbind, audits), file.path(cohort_dir, "audit.csv"), row.names = FALSE)
  roster_path <- file.path(cohort_dir, "session_paths.csv")
  utils::write.csv(roster[c(4L, 2L, 3L, 1L), ], roster_path, row.names = FALSE)

  class_dir <- file.path(scratch, "reference classification")
  dir.create(class_dir)
  labels <- transform(roster[c("mouse", "session")], rule_id = "fitted_primary", rule_version = "1",
                      label = rep(c("criterion-met", "criterion-unmet"), 2L))
  scope <- list(type = "cohort", sessions = roster[c("mouse", "session")])
  identity <- list(scope = scope)
  saveRDS(labels, file.path(class_dir, "labels.rds"))
  saveRDS(list(cache_key = identity, roster_sha256 = module$tts_cv_sha256(cohort_dir, "session_paths.csv")[[1L]],
               scope = scope, rule_id = "fitted_primary", rule_version = "1"),
          file.path(class_dir, "metadata.rds"))
  saveRDS(list(cache_key = identity, output_sha256 = module$tts_cv_sha256(class_dir, c("labels.rds", "metadata.rds"))),
          file.path(class_dir, "complete.rds"))
  reference <- module$run_context_switch_choice_comparison(class_dir, roster_path, file.path(scratch, "reference runs"),
                                                           workers = 1L)
  list(cohort_dir = cohort_dir, choice_run = reference, roster = roster, detail_paths = detail_paths,
       reference_labels = labels, classification_run = class_dir)
}

# Inputs: an R expression expected to fail and a regex naming the expected
# integrity failure. Returns NULL, or fails the test.
expect_heldout_runner_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Inputs: runner module, synthetic inputs and scratch root. Checks that dry
# planning validates from pinned data before dispatch and scopes reads to the
# selected sessions. Returns NULL.
test_heldout_runner_dry_plan <- function(module, fixture, scratch) {
  run <- module$run_context_switch_heldout
  output <- file.path(scratch, "dry run creates no directory")
  id <- fixture$roster$session[2L]
  fitter <- module$fit_heldout_session_labels
  on.exit(module$fit_heldout_session_labels <- fitter)
  module$fit_heldout_session_labels <- function(...) stop("Dry run attempted to fit a model.")
  before <- list.files(scratch, recursive = TRUE, all.files = TRUE, include.dirs = TRUE)
  pilot <- run(fixture$cohort_dir, fixture$choice_run, output, id, dry_run = TRUE)
  batch <- module$run_context_switch_heldout_batch(fixture$cohort_dir, fixture$choice_run, output,
                                                  workers = 2L, dry_run = TRUE)
  after <- list.files(scratch, recursive = TRUE, all.files = TRUE, include.dirs = TRUE)
  stopifnot(identical(before, after), identical(pilot$scope$sessions$session, id),
            setequal(batch$scope$sessions$session, fixture$roster$session),
            nrow(pilot$split_support) == 16L, nrow(batch$split_support) == 64L,
            all(pilot$split_support$seed == 12346L),
            all(subset(batch$split_support, session == id)$seed == 12346L),
            all(subset(pilot$split_support, design == "chronological")$n_fit == 11L))
  expect_heldout_runner_error(run(fixture$cohort_dir, fixture$choice_run, output, "CT990_2026-06-11", dry_run = TRUE),
                              "session|roster")
  historical <- file.path(scratch, "sac_tts_2026-11-08_195003_cohort")
  dir.create(historical)
  stopifnot(all(file.copy(list.files(fixture$cohort_dir, full.names = TRUE), historical)))
  expect_heldout_runner_error(run(historical, fixture$choice_run, output, id, dry_run = TRUE), "SHA-256|pin")

  path <- fixture$detail_paths[1L]
  hidden <- paste0(path, ".hidden")
  stopifnot(file.rename(path, hidden))
  tryCatch({
    run(fixture$cohort_dir, fixture$choice_run, output, id, dry_run = TRUE)
    expect_heldout_runner_error(run(fixture$cohort_dir, fixture$choice_run, output,
                                    fixture$roster$session[1L], dry_run = TRUE), "detail|SHA-256|trials")
  }, finally = stopifnot(file.rename(hidden, path)))

  path <- file.path(fixture$classification_run, "labels.rds")
  original <- readRDS(path)
  bytes <- readBin(path, "raw", n = file.info(path)$size)
  saveRDS(original[-1L, ], path)
  tryCatch(expect_heldout_runner_error(run(fixture$cohort_dir, fixture$choice_run, output, id, dry_run = TRUE),
                                       "classification|label|hash|changed|complete"),
           finally = writeBin(bytes, path))
  stopifnot(!file.exists(output))
}

# Inputs: script path, fixture, output directory, CLI flags and optional full
# session ID. Executes Rscript from scratch with space-containing absolute
# input paths. Returns process output or fails with the actual CLI diagnostic.
run_heldout_cli_fixture <- function(script, fixture, output, scratch, flag = character(), session = NULL) {
  old <- getwd()
  on.exit(setwd(old))
  setwd(scratch)
  args <- c("--vanilla", script, "--cohort-dir", fixture$cohort_dir, "--choice-run", fixture$choice_run,
            "--output-root", output, if (!is.null(session)) c("--session-id", session), flag)
  response <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(args),
                                        stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(response, "status"))) stop(paste(response, collapse = "\n"))
  response
}

# Inputs: runner module and completed run directory. Returns canonical tables
# after checking review files, scripts and both levels' exact SHA-256 digests.
read_heldout_test_run <- function(module, directory) {
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  marker <- readRDS(file.path(directory, "complete.rds"))
  archived <- file.path("scripts", "src", "Rcode", c("run_context_switch_heldout.R",
    "run_context_switch_heldout_batch.R", "context_switch_heldout_blocks.R", "context_switch_heldout_fits.R",
    "context_switch_heldout_summaries.R", "context_switch_paired_inference.R", "Rcode.Rproj"))
  required <- c("tables.rds", "metadata.rds", "run.log", "SUMMARY.md", archived)
  stopifnot(identical(marker$cache_key, metadata$cache_key),
            all(required %in% names(marker$output_sha256)),
            identical(marker$output_sha256, module$tts_cv_sha256(directory, names(marker$output_sha256))),
            any(grepl("inference.*[.]csv$", names(marker$output_sha256))),
            any(grepl("split_labels[.]csv$", names(marker$output_sha256))))
  tables <- readRDS(file.path(directory, "tables.rds"))
  index <- tables$session_index
  stopifnot(all(startsWith(index$result_path, "/")),
            all(grepl("/context_switch_heldout/", index$result_path, fixed = TRUE)),
            all(file.exists(index$result_path)), !anyDuplicated(index[c("mouse", "session")]),
            identical(index$result_sha256, unname(module$tts_cv_sha256("/", sub("^/", "", index$result_path)))),
            nrow(tables$split_labels) == 16L * nrow(index),
            nrow(tables$choice_counts) == 864L * nrow(index), nrow(tables$split$inference) == 60L)
  tables
}

# Inputs: runner module, synthetic inputs and completed pilot/cohort run
# tables. Checks canonical result row keys, pilot/batch identity, scoped whole
# reference inputs and group means reconstructed from saved mouse contributors.
check_heldout_saved_evidence <- function(module, fixture, pilot, batch) {
  id <- fixture$roster$session[2L]
  whole <- pilot$reference
  index <- pilot$session_index
  stopifnot(nrow(index) == 1L, identical(index$session, id), setequal(batch$session_index$session, fixture$roster$session),
            nrow(whole$counts) == 27L, all(whole$counts$session == id), nrow(whole$labels) == 1L,
            all(whole$session_estimates$session == id), nrow(whole$inference) == 10L,
            all(whole$cohort_estimates$n_mice == 0L))
  saved <- readRDS(index$result_path)
  cached <- readRDS(subset(batch$session_index, session == id)$result_path)
  stopifnot(identical(saved$split_labels, cached$split_labels), identical(saved$inner_folds, cached$inner_folds),
            identical(saved$choice_counts, cached$choice_counts), all(saved$split_labels$seed == 12346L),
            all(saved$split_labels$session == id), all(saved$split_labels$fit_status == "ok"),
            nrow(saved$blocks) == 22L, nrow(saved$block_evidence) == 24L,
            nrow(saved$assignments) == 16L * 24L, all(saved$inner_folds$row_id %in% saved$blocks$row_id),
            all(is.na(saved$block_evidence$accuracy_last_position[!saved$block_evidence$accuracy_included])),
            saved$block_evidence$accuracy_n_choices[saved$block_evidence$is_last_block] == 5L,
            is.list(saved$meta$cache_key))
  prior <- readRDS(file.path(fixture$choice_run, "mouse_estimates.rds"))
  stopifnot(isTRUE(all.equal(batch$reference$mouse_estimates, prior, check.attributes = FALSE)))
  curves <- subset(batch$split$cohort_estimates, design == "chronological" & portion == "shared" &
                     outcome == "post_first_correct_accuracy" & measure == "choice_probability" & position == 1L)
  contributors <- subset(batch$split$mouse_estimates, design == "chronological" & portion == "shared" &
                           outcome == "post_first_correct_accuracy" & measure == "choice_probability" &
                           position == 1L & paired)
  stopifnot(nrow(curves) == 2L, all(curves$n_mice == 2L))
  for (label in curves$label) {
    arm <- contributors[contributors$label == label, ]
    curve <- curves[curves$label == label, ]
    stopifnot(isTRUE(all.equal(curve$mean, mean(arm$mean))), isTRUE(all.equal(curve$sd, stats::sd(arm$mean))),
              setequal(strsplit(curve$mice, ";", fixed = TRUE)[[1L]], arm$mouse))
  }
}

# Inputs: runner module, synthetic inputs, a cohort output root and first run
# location. Checks session reuse, resumed publication, isolated detail
# invalidation, versioned fit settings and independent serial reruns.
test_heldout_runner_resume <- function(module, fixture, output, first) {
  run <- function(rerun = FALSE) module$run_context_switch_heldout_batch(fixture$cohort_dir, fixture$choice_run,
                                                                        output, workers = 1L, rerun = rerun)
  fitter <- module$fit_heldout_session_labels
  settings <- module$heldout_fit_settings
  on.exit({
    module$fit_heldout_session_labels <- fitter
    module$heldout_fit_settings <- settings
  })
  original <- read_heldout_test_run(module, first)
  module$fit_heldout_session_labels <- function(...) stop("An intact session cache was unexpectedly refit.")
  stopifnot(identical(run(), first))
  unlink(file.path(first, "complete.rds"))
  resumed <- run()
  stopifnot(!identical(resumed, first), !file.exists(file.path(first, "complete.rds")),
            identical(original$session_index, read_heldout_test_run(module, resumed)$session_index))
  cat("corrupt output bytes", file = file.path(resumed, "tables.rds"), append = TRUE)
  repaired <- run()
  stopifnot(!repaired %in% c(first, resumed),
            identical(original$session_index, read_heldout_test_run(module, repaired)$session_index))

  changed_id <- fixture$roster$session[4L]
  path <- fixture$detail_paths[4L]
  detail <- utils::read.csv(path)
  wrong <- detail
  wrong$correct[2L] <- !wrong$correct[2L]
  utils::write.csv(wrong, path, row.names = FALSE)
  expect_heldout_runner_error(module$run_context_switch_heldout(fixture$cohort_dir, fixture$choice_run, output,
                                                               changed_id, dry_run = TRUE), "count|reference")
  detail$synthetic_source_note <- "byte-only detail revision"
  utils::write.csv(detail, path, row.names = FALSE)
  invoked <- character()
  module$fit_heldout_session_labels <- function(assignments, blocks, seed) {
    invoked <<- c(invoked, unique(blocks$session))
    fitter(assignments, blocks, seed)
  }
  changed <- run()
  change <- read_heldout_test_run(module, changed)
  stopifnot(!length(invoked), !identical(changed, repaired),
            identical(change$choice_counts, original$choice_counts),
            all((change$session_index$result_path != original$session_index$result_path) ==
                  (change$session_index$session == changed_id)))
  old_hashes <- tools::md5sum(c(change$session_index$result_path, file.path(changed, "complete.rds")))

  module$fit_heldout_session_labels <- fitter
  module$heldout_fit_settings <- function() {
    value <- settings()
    value$version <- paste0(value$version, "-synthetic-invalidation")
    value
  }
  updated <- run()
  update <- read_heldout_test_run(module, updated)
  stopifnot(!identical(updated, changed), all(update$session_index$result_path != change$session_index$result_path),
            identical(update$split_labels, change$split_labels))
  module$heldout_fit_settings <- settings
  forced <- run(rerun = TRUE)
  serial <- read_heldout_test_run(module, forced)
  stopifnot(!forced %in% c(changed, updated), identical(old_hashes, tools::md5sum(names(old_hashes))),
            all(serial$session_index$result_path != change$session_index$result_path),
            identical(serial$split_labels, original$split_labels), identical(serial$split, original$split))
}

# Inputs: module with held-out readers, completed choice fixture and scratch
# directory. Verifies generated detail paths and independent outcome support.
test_heldout_resolved_details <- function(module, fixture, scratch) {
  generated <- file.path(scratch, "generated choice details")
  choice_run <- file.path(scratch, "resolved choice reference")
  stopifnot(dir.create(generated), dir.create(choice_run))
  files <- c("metadata.rds", "choice_counts.rds", "mouse_estimates.rds")
  stopifnot(all(file.copy(file.path(fixture$choice_run, files), choice_run)))
  collector <- readRDS(file.path(choice_run, "choice_counts.rds"))
  manifest <- collector$manifest
  paths <- file.path(generated, basename(manifest$detail_path))
  stopifnot(all(file.copy(manifest$detail_path, paths)))
  collector$manifest$detail_path <- paths
  saveRDS(collector, file.path(choice_run, "choice_counts.rds"))
  key <- readRDS(file.path(choice_run, "metadata.rds"))$cache_key
  saveRDS(list(cache_key = key, output_sha256 = module$tts_cv_sha256(choice_run, files)),
          file.path(choice_run, "complete.rds"))

  roster <- fixture$roster
  for (outcome in c("switch_persistence", "post_first_correct_accuracy")) {
    rows <- manifest$outcome == outcome
    field <- if (outcome == "switch_persistence") "persistence_detail" else "accuracy_detail"
    roster[[field]] <- paths[rows][match(roster$session, manifest$session[rows])]
  }
  roster_sha256 <- module$tts_cv_sha256(fixture$cohort_dir, "session_paths.csv")[[1L]]
  source <- module$read_heldout_reference(choice_run, roster, roster_sha256, module$tts_primary_session_rule())
  stopifnot(identical(source$manifest$detail_path, paths))
  wrong <- roster
  wrong$accuracy_detail[1L] <- wrong$accuracy_detail[2L]
  expect_heldout_runner_error(module$read_heldout_reference(choice_run, wrong, roster_sha256,
                                                           module$tts_primary_session_rule()), "paths")

  owner <- transform(roster[1L, ], seed = 12345L)
  cohort <- module$read_tts_cv_cohort(fixture$cohort_dir)
  audit <- subset(cohort$audit, session == owner$session)
  blocks <- subset(cohort$blocks, session == owner$session)
  detail <- subset(source$manifest, session == owner$session)
  counts <- subset(source$counts, session == owner$session)
  unlink(owner$persistence_detail)
  detail$detail_sha256 <- module$choice_file_digests(detail$detail_path)
  stopifnot(is.na(detail$detail_sha256[detail$outcome == "switch_persistence"]),
            !is.na(detail$detail_sha256[detail$outcome == "post_first_correct_accuracy"]))
  prepared <- module$prepare_heldout_session(owner, audit, blocks, detail, counts, list(),
                                             historical = FALSE, allow_missing = TRUE)
  accuracy <- subset(prepared$choice_counts, outcome == "post_first_correct_accuracy")
  persistence <- subset(prepared$choice_counts, outcome == "switch_persistence")
  stopifnot(all(is.finite(accuracy$blocks)), all(is.na(persistence$blocks)),
            all(nzchar(persistence$unavailable_reason)))
}

# Verify a checksummed legacy result can supply fit evidence to newly scored
# artifacts when the rule and detail bytes change. Args: runner module,
# synthetic input paths and scratch directory. Returns invisible NULL.
test_legacy_heldout_fit_reuse <- function(module, fixture, scratch) {
  plan <- module$plan_heldout_request(fixture$cohort_dir, fixture$choice_run,
                                     file.path(scratch, "legacy cache plan"), fixture$roster$session[1L], 1L)
  job <- plan$jobs[[1L]]
  direct_fit <- module$fit_heldout_session_labels
  saved_fit <- direct_fit(job$assignments, job$blocks, job$cache_key$seed)
  # Match the published legacy structure: no separate fit evidence table or
  # observed fields. Keep the original inner folds and full precision fit.
  label_fields <- setdiff(names(saved_fit$label),
    c("n_eligible", "median_tts", "p90_tts", "observed_iqr", "observed_mad_raw", "n_tts_gt5",
      "pct_tts_gt5", "location_pass", "spread_pass", "failure_combination"))
  legacy <- c(job[c("blocks", "block_evidence", "assignments", "choice_counts")],
              list(split_labels = saved_fit$label[label_fields], inner_folds = saved_fit$inner_folds,
                   meta = list(generator = "fit_heldout_session_labels", cache_key = job$cache_key,
                               units = module$heldout_units(), fitted_at = Sys.time())))
  legacy$meta$cache_key$version <- "context_switch_heldout_v1"
  legacy$meta$cache_key$rule <- module$tts_primary_session_rule()
  legacy$meta$cache_key$fit <- NULL
  path <- file.path(scratch, "published legacy heldout.rds")
  saveRDS(legacy, path)
  job$legacy_result <- cbind(job$key, result_path = path,
                            result_sha256 = unname(module$heldout_path_hashes(path)))
  job$path <- file.path(scratch, "regenerated heldout")
  rules <- module$tts_expanded_session_rules()
  job$rule <- transform(rules[rules$rule_id == "slow_15", ], rule_version = "2", abs_slope_limit = 0)
  job$cache_key$detail_sha256[1L] <- paste(rep("d", 64L), collapse = "")
  job$choice_counts$successes[which(job$choice_counts$successes > 0)[1L]] <- 0L

  calls <- 0L
  module$fit_heldout_session_labels <- function(...) {
    calls <<- calls + 1L
    direct_fit(...)
  }
  on.exit({
    module$fit_heldout_session_labels <- direct_fit
  })
  current <- readRDS(module$persist_heldout_session(job, FALSE)$path)
  stopifnot(calls == 0L, identical(current$choice_counts, job$choice_counts),
            identical(current$inner_folds, legacy$inner_folds),
            identical(current$split_labels[c("B", "A", "residual_iqr", "fit_status")],
                      legacy$split_labels[c("B", "A", "residual_iqr", "fit_status")]),
            all(current$split_labels$rule_id == "slow_15"), all(current$split_labels$rule_version == "2"),
            all(current$split_labels$label[current$split_labels$fit_status == "ok"] == "criterion-unmet"),
            all(current$fit_evidence$n_tts_gt5 == 0L),
            identical(current$fit_evidence$n_eligible, current$split_labels$n_fit))

  alternative <- job
  alternative$rule <- transform(rules[rules$rule_id == "slow_15", ], rule_version = "3", spread_limit = 0)
  alternative$legacy_result <- NULL
  alternative$cache_key$detail_sha256[1L] <- paste(rep("e", 64L), collapse = "")
  republished <- readRDS(module$persist_heldout_session(alternative, FALSE)$path)
  stopifnot(calls == 0L, all(republished$split_labels$rule_version == "3"),
            all(republished$split_labels$label[republished$split_labels$fit_status == "ok"] == "criterion-met"))

  changed <- job
  changed$blocks$tts[which(changed$blocks$row_id %in% changed$assignments$row_id[changed$assignments$fit_eligible])[1L]] <- 50
  changed_result <- readRDS(module$persist_heldout_session(changed, FALSE)$path)
  stopifnot(calls == 1L, any(changed_result$fit_evidence$n_tts_gt5 > 0L))

  bad_hash <- job
  bad_hash$path <- file.path(scratch, "bad legacy checksum")
  bad_hash$legacy_result$result_sha256 <- paste(rep("0", 64L), collapse = "")
  module$persist_heldout_session(bad_hash, FALSE)
  stopifnot(calls == 2L)
  invisible(NULL)
}

# Inputs: held-out runner environment and synthetic fixture with valid detail.
# Checks a versioned pilot reference and preservation of an auditless owner.
test_versioned_heldout_pilot <- function(module, fixture, scratch) {
  id <- fixture$roster$session[2L]
  cohort <- fixture$cohort_dir
  classifier <- file.path(scratch, "alternate heldout pilot classifier")
  dir.create(classifier)
  metadata <- readRDS(file.path(fixture$classification_run, "metadata.rds"))
  labels <- subset(fixture$reference_labels, session == id)
  rules <- module$tts_expanded_session_rules()
  alternative <- transform(rules[2L, ], rule_version = "2", abs_slope_limit = 100,
                            location_limit = 100, spread_limit = 100)
  metadata$rules <- rbind(rules, alternative)
  metadata$reference_rule <- rules[1L, ]
  metadata$scope <- list(type = "session", sessions = labels[c("mouse", "session")])
  labels <- rbind(labels, transform(labels, rule_id = alternative$rule_id, rule_version = "2",
                                     label = "criterion-met"))
  saveRDS(labels, file.path(classifier, "labels.rds"))
  saveRDS(metadata, file.path(classifier, "metadata.rds"))
  files <- c("labels.rds", "metadata.rds")
  saveRDS(list(cache_key = metadata$cache_key, output_sha256 = module$tts_cv_sha256(classifier, files)),
          file.path(classifier, "complete.rds"))
  choice <- module$run_context_switch_choice_comparison(classifier, file.path(cohort, "session_paths.csv"),
    file.path(scratch, "alternate heldout pilot choice"), session_id = id, workers = 1L,
    rule_id = alternative$rule_id, rule_version = "2")
  output <- file.path(scratch, "alternate heldout pilot runs")
  completed <- module$run_context_switch_heldout(cohort, choice, output, id,
    rule_id = alternative$rule_id, rule_version = "2")
  saved <- readRDS(file.path(completed, "metadata.rds"))
  tables <- readRDS(file.path(completed, "tables.rds"))
  cells <- subset(tables$split$session_estimates, design == "chronological" & position == 1L &
                  outcome == "post_first_correct_accuracy" & stratum == "combined")
  stopifnot(identical(as.list(saved$rule), as.list(alternative)), saved$scope$type == "session",
            identical(saved$scope$sessions$session, id), nrow(cells) == 2L,
            setequal(cells$portion, c("shared", "heldout")),
            all(cells$label == "criterion-met" & cells$rule_version == "2"))

  auditless <- file.path(scratch, "auditless frozen cohort")
  dir.create(auditless)
  stopifnot(file.copy(file.path(cohort, "session_paths.csv"), auditless))
  for (filename in c("blocks.csv", "audit.csv")) {
    rows <- utils::read.csv(file.path(cohort, filename))
    utils::write.csv(rows[rows$session != id, ], file.path(auditless, filename), row.names = FALSE)
  }
  completed <- module$run_context_switch_heldout(auditless, choice, output, id,
    rule_id = alternative$rule_id, rule_version = "2")
  unavailable <- readRDS(file.path(completed, "tables.rds"))
  stopifnot(nrow(unavailable$session_index) == 0L, identical(unavailable$reference$labels$session, id),
            identical(unavailable$session_status$session, id), unavailable$session_status$status == "unavailable",
            grepl("audit", unavailable$session_status$reason, ignore.case = TRUE),
            all(unavailable$split$inference$n_paired == 0L))
}

implementation <- "src/Rcode/run_context_switch_heldout.R"
if (!file.exists(implementation)) stop("Missing held-out analysis runner implementation.", call. = FALSE)
rcode <- normalizePath(dirname(implementation), mustWork = TRUE)
module <- new.env(parent = globalenv())
source(file.path(rcode, "run_context_switch_choice_comparison.R"), local = module)
source(implementation, local = module)
source(file.path(rcode, "run_context_switch_heldout_batch.R"), local = module)
scratch <- tempfile("heldout runner test ", tmpdir = ".cache")
dir.create(scratch)
scratch <- normalizePath(scratch)
tryCatch({
  fixture <- make_heldout_runner_fixture(module, scratch)
  test_versioned_heldout_pilot(module, fixture, scratch)
  test_heldout_runner_dry_plan(module, fixture, scratch)
  test_legacy_heldout_fit_reuse(module, fixture, scratch)
  test_heldout_resolved_details(module, fixture, scratch)
  pilot_root <- file.path(scratch, "pilot outputs")
  batch_root <- file.path(scratch, "batch outputs")
  id <- fixture$roster$session[2L]
  run_heldout_cli_fixture(file.path(rcode, "run_context_switch_heldout.R"), fixture, pilot_root, scratch, session = id)
  run_heldout_cli_fixture(file.path(rcode, "run_context_switch_heldout_batch.R"), fixture, batch_root, scratch,
                         flag = c("--workers", "2"))
  pilot_run <- list.dirs(pilot_root, full.names = TRUE, recursive = FALSE)
  batch_run <- list.dirs(batch_root, full.names = TRUE, recursive = FALSE)
  stopifnot(length(pilot_run) == 1L, length(batch_run) == 1L)
  pilot <- read_heldout_test_run(module, pilot_run)
  batch <- read_heldout_test_run(module, batch_run)
  check_heldout_saved_evidence(module, fixture, pilot, batch)
  archived <- file.path(pilot_run, "scripts", "src", "Rcode", basename(implementation))
  archived_output <- file.path(scratch, "archive dry run creates no directory")
  response <- run_heldout_cli_fixture(archived, fixture, archived_output, scratch, flag = "--dry-run", session = id)
  stopifnot(any(grepl(id, response, fixed = TRUE)), !file.exists(archived_output))
  test_heldout_runner_resume(module, fixture, batch_root, batch_run)
}, finally = unlink(scratch, recursive = TRUE))
cat("All held-out runner tests passed.\n")
