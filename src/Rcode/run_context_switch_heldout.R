# Run one held-out session and provide the shared I/O for the batch entry point.

.heldout_runner_file <- NULL
.heldout_runner_frame <- NULL
for (.heldout_runner_frame in rev(sys.frames())) {
  if (!is.null(.heldout_runner_frame$ofile)) {
    .heldout_runner_file <- .heldout_runner_frame$ofile
    break
  }
}
if (is.null(.heldout_runner_file)) {
  .heldout_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.heldout_runner_file)) .heldout_runner_file <- gsub("~+~", " ", .heldout_runner_file, fixed = TRUE)
}
.heldout_runner_dir <- dirname(normalizePath(.heldout_runner_file, mustWork = TRUE))
.heldout_runner_root <- dirname(dirname(.heldout_runner_dir))
source(file.path(.heldout_runner_dir, "run_context_switch_choice_comparison.R"), local = TRUE)
source(file.path(.heldout_runner_dir, "context_switch_heldout_fits.R"), local = TRUE)
source(file.path(.heldout_runner_dir, "context_switch_heldout_summaries.R"), local = TRUE)
source(file.path(.heldout_runner_dir, "context_switch_heldout_io.R"), local = TRUE)
rm(.heldout_runner_file, .heldout_runner_frame)

# Inputs: absolute or project-relative frozen cohort, completed whole-session
# choice run and output-root paths, one full session ID, logical flags, exact
# rule keys and optional resolved owners and legacy result index.
# Returns an absolute completed review directory, or a read-only plan.
run_context_switch_heldout <- function(cohort_dir, choice_run, output_root, session_id,
                                      dry_run = FALSE, rerun = FALSE, rule_id = "fitted_primary",
                                      rule_version = "1", resolved_roster = NULL, legacy_index = NULL) {
  validate_tts_cv_ids(session_id, "session_id")
  if (length(session_id) != 1L) stop("Supply exactly one full session ID.", call. = FALSE)
  run_heldout_request(cohort_dir, choice_run, output_root, session_id, 1L, dry_run, rerun,
                      rule_id, rule_version, resolved_roster, legacy_index)
}

# Inputs: review paths and flags as above; NULL session_id selects the entire
# roster, workers is a positive integer-valued scalar or NULL. Returns the
# absolute review path or a dry-run plan with scoped support and input hashes.
run_heldout_request <- function(cohort_dir, choice_run, output_root, session_id, workers, dry_run, rerun,
                                rule_id = "fitted_primary", rule_version = "1", resolved_roster = NULL,
                                legacy_index = NULL) {
  for (flag in list(dry_run, rerun)) {
    if (!is.logical(flag) || length(flag) != 1L || is.na(flag)) {
      stop("dry_run and rerun must be logical scalars.", call. = FALSE)
    }
  }
  started <- proc.time()[["elapsed"]]
  plan <- plan_heldout_request(cohort_dir, choice_run, output_root, session_id, workers, rule_id, rule_version,
                              resolved_roster, legacy_index)
  if (dry_run) return(plan)
  if (!rerun) {
    completed <- find_heldout_review(plan)
    if (!is.null(completed)) return(completed)
  }
  directory <- create_heldout_directory(plan$output_root)
  append_tts_cv_log(directory, paste("Started held-out", plan$scope$type, "review with", plan$workers, "workers"),
                    paste("Frozen cohort", plan$cohort_dir), paste("Whole-session reference", plan$choice_run),
                    paste("Sessions", paste(plan$roster$session, collapse = ", ")),
                    paste("Fit parameters", paste(names(plan$fit_settings), unlist(plan$fit_settings), collapse = ", ")))
  tryCatch({
    snapshot_heldout_sources(directory, plan$review_key$source_sha256)
    index <- collect_heldout_sessions(plan, directory, rerun)
    results <- lapply(index$result_path, readRDS)
    reported <- heldout_reported_cells(results, plan)
    tables <- list(reference = plan$reference,
      split = summarize_heldout_choices(reported$counts, reported$labels, plan$roster, rule = plan$rule),
      split_labels = reported$labels, session_index = index, choice_counts = reported$counts,
      session_status = plan$session_status)
    publish_heldout_review(directory, plan, tables, started)
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Held-out review failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Inputs: cohort, choice run and output-root filesystem paths, optional full
# session ID and worker count, versioned rule, optional resolved owner paths
# and legacy result index. Returns a read-only plan and jobs for auditable sessions.
plan_heldout_request <- function(cohort_dir, choice_run, output_root, session_id, workers, rule_id = "fitted_primary",
                                  rule_version = "1", resolved_roster = NULL, legacy_index = NULL) {
  supplied <- cohort_dir
  cohort_dir <- absolute_tts_cv_path(cohort_dir, must_exist = TRUE)
  choice_run <- absolute_tts_cv_path(choice_run, must_exist = TRUE)
  output_root <- absolute_tts_cv_path(output_root)
  frozen_names <- c("blocks.csv", "audit.csv", "session_paths.csv")
  frozen_sha256 <- tts_cv_sha256(cohort_dir, frozen_names)
  historical <- "sac_tts_2026-11-08_195003_cohort" %in% basename(c(path.expand(supplied), cohort_dir))
  if (historical) verify_tts_cv_historical_pins(frozen_sha256)
  cohort <- read_tts_cv_cohort(cohort_dir)
  if (!nrow(cohort$sessions)) stop("The frozen session roster is empty.", call. = FALSE)
  validate_tts_cv_columns(cohort$sessions, "input_csv", "frozen session roster")
  validate_tts_cv_ids(cohort$sessions$input_csv, "processed source paths")
  roster <- cohort$sessions[order(cohort$sessions$mouse, cohort$sessions$session, method = "radix"), ]
  roster$input_csv <- vapply(roster$input_csv, absolute_tts_cv_path, character(1), USE.NAMES = FALSE)
  fit_settings <- heldout_fit_settings()
  roster$seed <- as.integer(fit_settings$seed_base + seq_len(nrow(roster)) - 1L)
  rownames(roster) <- NULL
  if (!is.null(session_id) && !session_id %in% roster$session) {
    stop("Unknown full session ID in frozen roster: ", session_id, call. = FALSE)
  }
  source <- read_heldout_reference(choice_run, roster, frozen_sha256[["session_paths.csv"]],
    list(id = rule_id, version = rule_version), session_id, resolved_roster)
  rule <- source$rule
  if (!is.null(session_id)) {
    roster <- roster[roster$session == session_id, , drop = FALSE]
  }
  roster <- resolve_outcome_roster(roster, resolved_roster)
  rownames(roster) <- NULL
  owner <- roster[c("mouse", "session")]
  scope <- list(type = if (is.null(session_id)) "cohort" else "session", sessions = owner)
  has_audit <- roster$session %in% cohort$audit$session
  session_status <- transform(owner, status = ifelse(has_audit, "produced", "unavailable"),
                              reason = ifelse(has_audit, "", "no_block_audit"))
  detail <- source$manifest[source$manifest$session %in% roster$session[has_audit],
                            c("mouse", "session", "outcome", "detail_path")]
  detail <- detail[order(match(detail$session, roster$session), detail$outcome, method = "radix"), ]
  rownames(detail) <- NULL
  allow_missing <- !historical && all(c("persistence_detail", "accuracy_detail") %in% names(roster))
  detail$detail_sha256 <- if (allow_missing) choice_file_digests(detail$detail_path) else
    unname(heldout_path_hashes(detail$detail_path))
  needs_mapping <- setdiff(detail$session[detail$outcome == "post_first_correct_accuracy" & is.na(detail$detail_sha256)],
                          detail$session[detail$outcome == "switch_persistence" & is.na(detail$detail_sha256)])
  independent <- as.character(roster$trial_csv[roster$session %in% needs_mapping])
  independent <- independent[!is.na(independent) & file.exists(independent)]
  independent_sha256 <- heldout_path_hashes(independent)

  fit_sources <- unique(file.path("src/Rcode", c("run_context_switch_heldout.R", "context_switch_heldout_io.R",
    "context_switch_heldout_blocks.R", "context_switch_heldout_fits.R", "tts_criterion.R",
    "tts_session_classification.R", tts_cv_source_names())))
  plotter <- "src/Rcode/plot_context_switch_heldout.R"
  source_names <- c(fit_sources, file.path("src/Rcode", c("run_context_switch_heldout_batch.R",
    "context_switch_heldout_summaries.R", "context_switch_choice_summaries.R", "context_switch_paired_inference.R",
    "run_context_switch_choice_comparison.R", "context_switch_choice_counts.R",
    "plot_context_switch_choice_comparison.R")), if (file.exists(file.path(.heldout_runner_root, plotter))) plotter)
  source_sha256 <- tts_cv_sha256(.heldout_runner_root, source_names)
  fit_key <- list(version = "context_switch_heldout_v1", r_version = R.version.string,
                  glmnet_version = as.character(utils::packageVersion("glmnet")), fit_settings = fit_settings,
                  frozen_sha256 = frozen_sha256, source_sha256 = source_sha256[fit_sources])
  review_key <- list(fit = fit_key, scope = scope, seeds = roster[c("mouse", "session", "seed")],
                     cohort_dir = cohort_dir, choice_run = choice_run, input_sha256 = source$sha256,
                     rule = rule, detail_manifest = detail, source_sha256 = source_sha256,
                     session_status = session_status)
  if (length(independent_sha256)) review_key$independent_sha256 <- independent_sha256

  references <- summarize_heldout_reference(source, roster, rule, verify_whole = is.null(session_id))
  if (!is.null(legacy_index)) {
    validate_tts_cv_roster(legacy_index)
    validate_tts_cv_columns(legacy_index, c("result_path", "result_sha256"), "legacy result index")
  }
  jobs <- lapply(which(has_audit), function(index) {
    session <- roster[index, ]
    id <- session$session
    audit <- cohort$audit[cohort$audit$session == id, ]
    original <- cohort$blocks[cohort$blocks$session == id, ]
    blocks <- original[order(original$block_ix), ]
    rownames(blocks) <- NULL
    trace <- detail[detail$session == id, ]
    job <- prepare_heldout_session(session, audit, blocks, trace, references$counts[references$counts$session == id, ],
                                  fit_key, historical, allow_missing = allow_missing)
    job$rule <- rule
    if (!is.null(legacy_index)) {
      matches <- legacy_index$session == id & legacy_index$mouse == session$mouse
      if (any(matches)) job$legacy_result <- legacy_index[matches, , drop = FALSE]
    }
    job
  })
  support <- bind_heldout_results(jobs, "support")
  if (is.null(support)) {
    support <- cbind(owner[FALSE, ], design = character(), fold = integer(), seed = integer(),
                     heldout_split_support(data.frame())[FALSE, ])
  }
  present <- !is.na(detail$detail_sha256)
  input_paths <- c(file.path(cohort_dir, frozen_names), names(source$sha256),
                   detail$detail_path[present], names(independent_sha256))
  input_sha256 <- stats::setNames(c(unname(frozen_sha256), unname(source$sha256),
                                   detail$detail_sha256[present], unname(independent_sha256)), input_paths)
  plan <- list(scope = scope, roster = roster, cohort_dir = cohort_dir, choice_run = choice_run,
               output_root = output_root, workers = heldout_worker_count(max(1L, length(jobs)), workers),
               fit_settings = fit_settings, reference = references, rule = rule, jobs = jobs,
               split_support = support, detail_manifest = detail, review_key = review_key, session_status = session_status,
               historical = historical,
               input_sha256 = input_sha256, classification_run = source$classification_run)
  verify_heldout_inputs(plan)
  plan
}

# Input: none. Returns versioned fit parameters and seed origin for provenance
# and cache identity. Units follow fit_split_label() in the scientific module.
heldout_fit_settings <- function() {
  list(version = "heldout_additive_v1", model_formula = "rewards_plus_side", alpha = 0.5,
       lambda_choice = "lambda.min", minimum_fit_rows = 10L, n_inner_folds = 10L, seed_base = 12345L)
}

# Inputs: one scoped roster row, audit and frozen TTS block data.frames, two
# trial manifest rows, that session's verified whole-session counts, common
# fit key, historical flag, and opt-in for independently missing outcome
# files. Returns the validated H1 session,
# split support and fit identity. No model fit or file write is performed.
prepare_heldout_session <- function(session, audit, blocks, detail, reference_counts, fit_key, historical,
                                    allow_missing = FALSE) {
  key <- session[c("mouse", "session")]
  paths <- stats::setNames(detail$detail_path, detail$outcome)
  digests <- stats::setNames(detail$detail_sha256, detail$outcome)
  p <- if (!allow_missing || !is.na(digests[["switch_persistence"]])) {
    read_heldout_trials(paths[["switch_persistence"]], key)
  }
  a <- if (!allow_missing || !is.na(digests[["post_first_correct_accuracy"]])) {
    read_heldout_trials(paths[["post_first_correct_accuracy"]], key)
  }
  mapping <- if (allow_missing && is.null(a) && !is.null(p)) read_heldout_original_mapping(session, audit)
  terminals <- c("CT016_2026-05-10_170741" = 79L, "CT024_2026-05-25_173624" = 64L,
                 "CT024_2026-06-03_143126" = 54L)
  allowed <- historical && session$session %in% names(terminals)
  prepared <- prepare_block_choices(audit, blocks, p, a, allow_extra_terminal = allowed,
                                     block_mapping = mapping, allow_missing = allow_missing)
  extra <- prepared$block_evidence$block_ix[!prepared$block_evidence$in_frozen_audit]
  if (length(extra) && (!allowed || extra != terminals[[session$session]])) {
    stop("Unexpected extra terminal block for ", session$session, call. = FALSE)
  }
  assignments <- assign_heldout_blocks(audit)
  counts <- count_split_choices(assignments, prepared, reference_counts)
  splits <- unique(assignments[c("design", "fold")])
  support <- lapply(seq_len(nrow(splits)), function(index) {
    split <- splits[index, ]
    rows <- assignments$design == split$design & assignments$fold == split$fold
    cbind(key, split, seed = session$seed, heldout_split_support(assignments[rows, ]))
  })
  list(key = key, path = file.path(dirname(session$input_csv), "context_switch_heldout"),
       cache_key = c(fit_key, as.list(key), list(seed = session$seed, detail_sha256 = digests)),
       blocks = blocks, block_evidence = prepared$block_evidence, assignments = assignments,
       choice_counts = counts, support = do.call(rbind, support))
}

# Inputs: scoped session count and requested workers (NULL or positive
# integer). Returns available worker count capped by scope, serial on Windows.
heldout_worker_count <- function(n_sessions, workers) {
  if (!is.null(workers) && (!is.numeric(workers) || length(workers) != 1L || !is.finite(workers) ||
      workers < 1 || workers != floor(workers))) stop("workers must be a positive integer.", call. = FALSE)
  if (.Platform$OS.type == "windows") return(1L)
  available <- if (nzchar(Sys.which("nproc"))) {
    suppressWarnings(as.integer(system2("nproc", stdout = TRUE)))
  } else parallel::detectCores()
  if (length(available) != 1L || is.na(available) || available < 1L) available <- 1L
  if (is.null(workers)) workers <- available
  as.integer(min(workers, available, n_sessions))
}

# Inputs: validated plan, writable review directory and logical rerun flag.
# Returns one verified immutable-session path and SHA-256 per scoped owner.
collect_heldout_sessions <- function(plan, directory, rerun) {
  owners <- plan$scope$sessions[plan$session_status$status == "produced", , drop = FALSE]
  rownames(owners) <- NULL
  if (!nrow(owners)) return(cbind(owners, result_path = character(), result_sha256 = character()))
  variables <- c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
  previous <- Sys.getenv(variables, unset = NA_character_)
  do.call(Sys.setenv, as.list(stats::setNames(rep("1", length(variables)), variables)))
  on.exit({
    if (any(!is.na(previous))) do.call(Sys.setenv, as.list(previous[!is.na(previous)]))
    if (anyNA(previous)) Sys.unsetenv(names(previous)[is.na(previous)])
  })
  # Each job can publish a complete session independently of other jobs.
  run_job <- function(job) tryCatch(persist_heldout_session(job, rerun), error = identity)
  results <- if (plan$workers == 1L) lapply(plan$jobs, run_job) else {
    parallel::mclapply(plan$jobs, run_job, mc.cores = plan$workers, mc.set.seed = FALSE, mc.preschedule = FALSE)
  }
  for (index in seq_along(results)) {
    result <- results[[index]]
    id <- owners$session[index]
    if (!is.list(result) || is.null(result$path)) {
      reason <- if (inherits(result, "error")) conditionMessage(result) else paste(result, collapse = " ")
      stop("Held-out session ", id, " failed. ", reason, call. = FALSE)
    }
    append_tts_cv_log(directory, sprintf("%s %s in %.2f seconds", if (result$reused) "Reused" else "Saved",
                                         id, result$elapsed))
  }
  paths <- vapply(results, "[[", character(1), "path")
  hashes <- unname(heldout_path_hashes(paths))
  recorded <- vapply(results, "[[", character(1), "sha256")
  if (!identical(hashes, recorded)) stop("Session results changed while collecting the run.", call. = FALSE)
  cbind(owners, result_path = paths, result_sha256 = hashes)
}

# Inputs: saved results for completed owners and the verified plan. Returns
# labeled/count cells for every owner and split, including unknown count cells
# (NA successes and blocks) for owners without a block audit.
heldout_reported_cells <- function(results, plan) {
  counts <- bind_heldout_results(results, "choice_counts")
  labels <- bind_heldout_results(results, "split_labels")
  missing <- plan$session_status[plan$session_status$status == "unavailable", ]
  if (nrow(missing)) {
    splits <- data.frame(design = rep(c("five_fold", "ten_fold", "chronological"), c(5L, 10L, 1L)),
                         fold = c(1:5, 1:10, 1L))
    unavailable <- merge(missing[c("mouse", "session", "reason")], splits, by = NULL)
    unavailable$seed <- plan$roster$seed[match(unavailable$session, plan$roster$session)]
    unavailable$fit_status <- unavailable$reason
    unavailable$warnings <- ""
    unknown <- merge(unavailable[c("mouse", "session", "design", "fold", "reason")], heldout_count_grid(), by = NULL)
    unknown <- merge(unknown, data.frame(portion = c("shared", "heldout")), by = NULL)
    unknown$unavailable_reason <- unknown$reason
    unknown$reason <- NULL
    unknown$successes <- unknown$blocks <- NA_integer_
    missing_labels <- evaluate_tts_rules(unavailable, plan$rule)
    if (length(results)) {
      if (is.null(counts$unavailable_reason)) counts$unavailable_reason <- ""
      for (field in setdiff(names(labels), names(missing_labels))) missing_labels[[field]] <- NA
    }
    labels <- rbind(labels, missing_labels)
    counts <- rbind(counts, unknown)
  }
  list(counts = counts, labels = labels)
}

# Inputs: validated job and rerun flag. Returns its verified result path, SHA,
# elapsed seconds and reuse flag. Fit reuse is independent of score reuse.
persist_heldout_session <- function(job, rerun) {
  started <- proc.time()[["elapsed"]]
  rule <- heldout_job_rule(job)
  cache_key <- c(job$cache_key, list(scoring_format = "heldout_evidence_v2", scoring_rule = rule))
  identity <- heldout_fit_identity(job$cache_key, job$blocks, job$assignments)
  fitted <- NULL
  if (!rerun) {
    for (directory in heldout_saved_directories(job$path)) {
      marker <- read_choice_completion(directory, "result.rds")
      if (is.null(marker)) next
      path <- file.path(directory, "result.rds")
      result <- tryCatch(readRDS(path), error = function(failure) NULL)
      if (identical(marker$cache_key, cache_key) && valid_heldout_session_result(result, job)) {
        return(list(path = path, sha256 = marker$output_sha256[["result.rds"]], reused = TRUE,
                    elapsed = proc.time()[["elapsed"]] - started))
      }
      if (is.null(fitted) && is.list(result) && identical(marker$cache_key, result$meta$cache_key)) {
        fitted <- read_compatible_heldout_fit(result, job, identity)
      }
    }
    if (is.null(fitted) && !is.null(job$legacy_result)) {
      indexed <- job$legacy_result
      keys <- c("mouse", "session", "result_path", "result_sha256")
      if (is.data.frame(indexed) && nrow(indexed) == 1L && all(keys %in% names(indexed)) &&
          identical(as.list(indexed[c("mouse", "session")]), as.list(job$key))) {
        result <- tryCatch({
          digest <- unname(heldout_path_hashes(indexed$result_path))
          if (identical(digest, indexed$result_sha256)) readRDS(indexed$result_path)
        }, error = function(failure) NULL)
        fitted <- read_compatible_heldout_fit(result, job, identity)
      }
    }
  }
  if (is.null(fitted)) {
    fitted <- fit_heldout_session_labels(job$assignments, job$blocks, job$cache_key$seed)
    fitted$fitted_at <- Sys.time()
  }
  result <- c(job[c("blocks", "block_evidence", "assignments", "choice_counts")],
              list(split_labels = evaluate_tts_rules(fitted$evidence, rule), fit_evidence = fitted$evidence,
                   inner_folds = fitted$inner_folds,
                   meta = list(generator = "fit_heldout_session_labels", cache_key = cache_key,
                               fit_identity = identity, units = heldout_units(), fitted_at = fitted$fitted_at)))
  if (!valid_heldout_session_result(result, job)) stop("Held-out fit returned malformed saved tables.", call. = FALSE)
  directory <- create_heldout_directory(job$path)
  path <- file.path(directory, "result.rds")
  save_tts_cv_rds(result, path)
  digest <- tts_cv_sha256(directory, "result.rds")
  save_tts_cv_rds(list(cache_key = cache_key, output_sha256 = digest), file.path(directory, "complete.rds"))
  list(path = path, sha256 = digest[[1L]], reused = FALSE, elapsed = proc.time()[["elapsed"]] - started)
}

# Input: scored job with optional single registry row. Returns that validated
# definition or the built-in default, in registry units.
heldout_job_rule <- function(job) {
  rule <- job$rule
  if (is.null(rule)) return(tts_expanded_session_rules()[1L, ])
  rule <- validate_tts_rules(rule)
  if (nrow(rule) != 1L) stop("A held-out job requires one versioned rule.", call. = FALSE)
  rule
}

# Inputs: save/job metadata and frozen session blocks and assignments.
# Returns the estimator identity, keyed split membership and exact numerical
# inputs used by any split fit. Choice data, rules and exposure ranks do not
# enter the identity. TTS and nrew are choices and preceding rewarded trials.
heldout_fit_identity <- function(key, blocks, assignments) {
  fields <- c("version", "r_version", "glmnet_version", "fit_settings", "mouse", "session", "seed")
  input_columns <- c("mouse", "session", "block_ix", "row_id", "tts", "nrew", "side")
  selected <- unique(assignments$row_id[assignments$fit_eligible])
  inputs <- blocks[match(selected, blocks$row_id), input_columns]
  inputs$tts <- as.numeric(inputs$tts)
  inputs$nrew <- as.numeric(inputs$nrew)
  inputs$side <- as.character(inputs$side)
  list(estimator = key[fields], assignments = as.list(assignments), training = as.list(inputs))
}

# Inputs: a checksummed RDS result, current job and independent fit identity.
# Returns verified evidence/inner folds, including original failures, or NULL
# when saved results cannot supply compatible evidence.
read_compatible_heldout_fit <- function(result, job, identity) {
  if (!is.list(result) || !identical(result$meta$generator, "fit_heldout_session_labels")) return(NULL)
  saved_identity <- tryCatch(heldout_fit_identity(result$meta$cache_key, result$blocks, result$assignments),
                             error = function(failure) NULL)
  if (!identical(saved_identity, identity)) return(NULL)
  evidence <- result$fit_evidence
  if (is.null(evidence)) {
    # The published v1 format includes full-precision fitted features and all
    # classification-block assignments, allowing the observed features to be restored.
    if (!identical(result$meta$cache_key$version, "context_switch_heldout_v1") ||
        !identical(result$meta$cache_key$rule, tts_primary_session_rule())) return(NULL)
    evidence <- tryCatch(recover_heldout_fit_evidence(result$split_labels, result$assignments, result$blocks),
                         error = function(failure) NULL)
  } else if (!identical(result$meta$fit_identity, identity)) return(NULL)
  if (!valid_heldout_fit_evidence(evidence, result$inner_folds, job)) return(NULL)
  list(evidence = evidence, inner_folds = result$inner_folds, fitted_at = result$meta$fitted_at)
}

# Inputs: result list or NULL and its validated session job. Returns logical(1)
# indicating exact scoring input and rule, with compatible fit evidence.
valid_heldout_session_result <- function(result, job) {
  rule <- heldout_job_rule(job)
  cache_key <- c(job$cache_key, list(scoring_format = "heldout_evidence_v2", scoring_rule = rule))
  if (!is.list(result) || !identical(result$meta$cache_key, cache_key)) return(FALSE)
  for (field in c("blocks", "block_evidence", "assignments", "choice_counts")) {
    if (!identical(result[[field]], job[[field]])) return(FALSE)
  }
  fit <- read_compatible_heldout_fit(result, job, heldout_fit_identity(job$cache_key, job$blocks, job$assignments))
  !is.null(fit) && identical(result$split_labels, evaluate_tts_rules(fit$evidence, rule))
}

# Inputs: rule-independent split features, attempted inner folds and current
# job. Returns logical(1) for owner, fit support, settings and fold coverage.
valid_heldout_fit_evidence <- function(features, inner, job) {
  keys <- c("mouse", "session", "design", "fold")
  columns <- c(keys, "seed", "fit_status", "reason", "n_fit", "n_eligible", "model_formula", "alpha",
               "lambda_choice", "B", "A", "residual_iqr", names(observed_session_tts(numeric())))
  settings <- job$cache_key$fit_settings
  if (!is.data.frame(features) || !is.data.frame(inner) || !all(columns %in% names(features)) ||
      !all(c(keys, "row_id", "block_ix", "fold_id") %in% names(inner)) ||
      !identical(as.list(features[keys]), as.list(job$support[keys])) ||
      !isTRUE(all(features$seed == job$cache_key$seed & features$n_fit == job$support$n_fit &
                    features$n_eligible == job$support$n_fit & features$model_formula == settings$model_formula &
                    features$alpha == settings$alpha & features$lambda_choice == settings$lambda_choice)) ||
      !all(features$fit_status %in% c("ok", "fit_error", "insufficient_blocks", "constant_response",
                                     "missing_side", "insufficient_side_variation"))) return(FALSE)
  attempted <- features[features$fit_status %in% c("ok", "fit_error"), ]
  selected <- job$assignments$fit_eligible &
    heldout_summary_keys(job$assignments, keys) %in% heldout_summary_keys(attempted, keys)
  expected <- job$assignments[selected, c(keys, "row_id", "block_ix")]
  if (!identical(as.list(inner[names(expected)]), as.list(expected))) return(FALSE)
  folds <- lapply(attempted$n_fit, make_block_cv_folds, seed = job$cache_key$seed, nfolds = settings$n_inner_folds)
  identical(inner$fold_id, as.integer(unlist(folds)))
}

# Inputs: list of identically structured session results and character table
# name. Returns a row-bound data.frame in scoped session and split order.
bind_heldout_results <- function(results, field) {
  if (!length(results)) return(NULL)
  result <- do.call(rbind, lapply(results, "[[", field))
  rownames(result) <- NULL
  result
}

# Inputs: CLI argument vector and logical batch flag. Returns named arguments
# for the corresponding runner. Paths may contain spaces.
parse_heldout_cli <- function(arguments, batch) {
  flags <- c("dry_run", "rerun")
  required <- c("cohort_dir", "choice_run", "output_root", if (!batch) "session_id")
  allowed <- c(required, flags, "rule_id", "rule_version", if (batch) "workers")
  options <- list()
  while (length(arguments)) {
    option <- gsub("-", "_", substring(arguments[1L], 3L), fixed = TRUE)
    if (!startsWith(arguments[1L], "--") || !option %in% allowed || option %in% names(options)) {
      stop("Unknown or duplicate option ", arguments[1L], call. = FALSE)
    }
    if (option %in% flags) {
      options[[option]] <- TRUE
      arguments <- arguments[-1L]
    } else {
      if (length(arguments) < 2L || startsWith(arguments[2L], "--")) {
        stop("Missing value for ", arguments[1L], call. = FALSE)
      }
      options[[option]] <- if (option == "workers") suppressWarnings(as.numeric(arguments[2L])) else arguments[2L]
      arguments <- arguments[-c(1L, 2L)]
    }
  }
  missing <- setdiff(required, names(options))
  if (length(missing)) stop("Specify ", paste0("--", gsub("_", "-", missing, fixed = TRUE), collapse = ", "), call. = FALSE)
  options
}

# Input: completed directory path or dry-run plan. Prints run or scope/support
# information and returns the input invisibly.
print_heldout_request <- function(result) {
  if (is.list(result)) {
    cat(sprintf("Planned %d split fits across %d sessions with %d workers.\n",
                nrow(result$split_support), nrow(result$roster), result$workers),
        paste(result$roster$session, collapse = "\n"), "\n", sep = "")
    print(result$split_support[c("session", "design", "fold", "seed", "n_original", "n_fit")], row.names = FALSE)
  } else cat(result, "\n", sep = "")
  invisible(result)
}

if (sys.nframe() == 0L) {
  print_heldout_request(do.call(run_context_switch_heldout, parse_heldout_cli(commandArgs(TRUE), batch = FALSE)))
}
