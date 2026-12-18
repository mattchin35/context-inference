# Preview or run a named context-switch cohort, or render a completed report.

.rerun_script <- NULL
for (.rerun_frame in rev(sys.frames())) {
  if (!is.null(.rerun_frame$ofile)) {
    .rerun_script <- .rerun_frame$ofile
    break
  }
}
if (is.null(.rerun_script)) {
  .rerun_script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.rerun_script)) .rerun_script <- gsub("~+~", " ", .rerun_script, fixed = TRUE)
}
.rerun_directory <- dirname(normalizePath(.rerun_script, mustWork = TRUE))
.rerun_repository <- dirname(dirname(.rerun_directory))
for (.rerun_module in c("context_switch_cohort.R", "run_tts_criterion_batch.R", "run_tts_session_classification.R",
                        "run_context_switch_choice_comparison.R", "run_context_switch_engagement_batch.R",
                        "run_context_switch_heldout_batch.R", "context_switch_robustness.R",
                        "context_switch_rule_comparison.R", "plot_tts_criterion.R", "render_context_switch_report.R")) {
  source(file.path(.rerun_directory, .rerun_module), local = TRUE)
}
rm(.rerun_script, .rerun_frame, .rerun_module)

# Inputs: parsed rerun request and optional positive worker count. Returns a
# read-only preview or the absolute directory of a completed saved report.
run_context_switch_rerun <- function(request, workers = NULL) {
  if (!is.null(request$render_only)) {
    directory <- absolute_tts_cv_path(request$render_only, must_exist = TRUE)
    saved <- rerun_stage_rds(directory, "run.rds")
    output <- render_context_switch_report(output_root = dirname(directory), saved = saved)
    publish_rerun_latest(output, saved)
    return(output)
  }
  start <- proc.time()[["elapsed"]]
  resolved <- resolve_context_switch_cohort(request)
  request <- resolved$request
  cross <- file.path(request$data_root, "cross_mouse_analysis")
  root <- function(stage) file.path(cross, stage)
  rules <- read_tts_rule_registry(request$rules_file)
  selected <- c(request$reference, request$compare)
  rule_rows <- stats::setNames(lapply(selected, function(key) {
    fields <- strsplit(key, "@", fixed = TRUE)[[1L]]
    select_tts_rule(rules, fields[1L], fields[2L])
  }), selected)
  check_rerun_rule_history(rules, root("tts_session_classification"))
  snapshot <- prepare_context_switch_snapshot(resolved)
  if (request$preview) {
    return(list(cohort = request$cohort, roster = resolved$scope$sessions[c("mouse", "session", "session_order", "seed")],
      status = snapshot$status, changes = snapshot$changes, unresolved = resolved$unresolved,
      cv = snapshot$cv[c("feasible", "support")], pilot = request$pilot, rules = do.call(rbind, rule_rows)))
  }

  inputs <- prepare_rerun_choices(resolved)
  pilot <- request$pilot
  warnings <- character()
  withCallingHandlers({
    cv <- NULL
    if (is.null(pilot) && snapshot$cv$feasible) cv <- run_tts_cv(snapshot$directory, root("tts_cv"), workers = workers)
    reference <- rule_rows[[request$reference]]
    if (is.null(pilot)) {
      criterion <- run_tts_criterion_batch(snapshot$directory, root("tts_criterion"), workers = workers)
      classifier <- run_classification_request(criterion, root("tts_session_classification"), NULL, workers,
        dry_run = FALSE, rerun = FALSE, expanded = TRUE, ranked_roster = resolved$roster, rules = rules, reference = reference)
    } else {
      criterion <- run_tts_criterion(snapshot$directory, pilot, root("tts_criterion"))
      classifier <- run_tts_session_classification(criterion, pilot, root("tts_session_classification"),
        expanded = TRUE, ranked_roster = resolved$roster, rules = rules, reference = reference)
    }
    labels <- rerun_stage_rds(classifier, "labels.rds")
    reference_labels <- labels[labels$rule_id == reference$rule_id & labels$rule_version == reference$rule_version, ]
    roster_file <- file.path(snapshot$directory, "session_paths.csv")
    legacy_index <- if (resolved$historical) rerun_stage_csv(context_switch_historical_preset()$heldout, "session_index.csv")
    stages <- list(cv = cv, criterion = criterion, classification = classifier, rules = list())
    full <- c(request$reference, request$full)
    for (key in selected) {
      rule <- rule_rows[[key]]
      choice <- run_context_switch_choice_comparison(classifier, roster_file, root("context_switch_choice_comparison"),
        session_id = pilot, workers = workers, rule_id = rule$rule_id, rule_version = rule$rule_version,
        resolved_roster = inputs$owners)
      order <- run_rerun_order(classifier, rule, pilot)
      if (is.null(pilot)) {
        engagement <- run_context_switch_engagement_batch(snapshot$directory, classifier, root("context_switch_engagement"),
          workers = workers, rule_id = rule$rule_id, rule_version = rule$rule_version, resolved_roster = inputs$owners)
        heldout <- run_context_switch_heldout_batch(snapshot$directory, choice, root("context_switch_heldout"),
          workers = workers, rule_id = rule$rule_id, rule_version = rule$rule_version, resolved_roster = inputs$owners,
          legacy_index = legacy_index)
      } else {
        engagement <- run_context_switch_engagement(snapshot$directory, classifier, root("context_switch_engagement"), pilot,
          rule_id = rule$rule_id, rule_version = rule$rule_version, resolved_roster = inputs$owners)
        heldout <- run_context_switch_heldout(snapshot$directory, choice, root("context_switch_heldout"), pilot,
          rule_id = rule$rule_id, rule_version = rule$rule_version, resolved_roster = inputs$owners, legacy_index = legacy_index)
      }
      robustness <- if (key %in% full) run_rerun_robustness(heldout, order, resolved$historical)
      stages$rules[[key]] <- list(choice = choice, order = order, engagement = engagement, heldout = heldout,
        robustness = robustness)
    }
    override <- if (is.null(pilot)) request$example
    example <- prepare_rerun_example(reference_labels, snapshot, inputs$owners, criterion, override, resolved$historical)
    saved_snapshot <- snapshot[c("directory", "roster_sha256", "frozen_sha256", "status", "changes")]
    saved_snapshot$cv_support <- snapshot$cv$support
    saved_snapshot$historical <- resolved$historical
    stage_paths <- c(stages[c("cv", "criterion", "classification")], unlist(stages$rules, recursive = FALSE))
    stage_paths <- unique(as.character(unlist(stage_paths, use.names = FALSE)))
    saved <- list(version = "context_switch_rerun_v1", request = request, snapshot = saved_snapshot,
      cohort_root = resolved$cohort_root, scope = resolved$scope[c("type")], roster = resolved$roster,
      history = resolved$history, source_manifest = inputs$manifest, rules = rule_rows, stages = stages,
      stage_marker_sha256 = stats::setNames(context_switch_path_hashes(file.path(stage_paths, "complete.rds")), stage_paths),
      example = example, elapsed_seconds = proc.time()[["elapsed"]] - start, warnings = unique(warnings))
    saved$scope$sessions <- inputs$owners
    if (length(request$compare)) {
      comparison <- prepare_rerun_comparison(saved, labels, root("context_switch_rule_comparison"))
      saved$stages$comparison <- comparison
      saved$stage_marker_sha256[comparison] <- context_switch_path_hashes(file.path(comparison, "complete.rds"))
    }
    scope_root <- if (is.null(pilot)) resolved$cohort_root else file.path(resolved$cohort_root, "pilots", pilot)
    output <- render_context_switch_report(output_root = scope_root, saved = saved)
  }, warning = function(warning) warnings <<- c(warnings, conditionMessage(warning)))
  publish_rerun_latest(output, saved)
  publish_context_switch_snapshot(resolved, snapshot)
  output
}

# Inputs: active registry and stage root. Checks previous verified definitions
# for any repeated exact rule ID/version. Returns invisible NULL.
check_rerun_rule_history <- function(rules, classification_root) {
  for (directory in list.dirs(classification_root, full.names = TRUE, recursive = FALSE)) {
    if (is.null(read_choice_completion(directory, "metadata.rds"))) next
    old <- readRDS(file.path(directory, "metadata.rds"))$rules
    if (is.null(old)) next
    for (i in seq_len(nrow(old))) {
      previous <- old[i, ]
      current <- rules[rules$rule_id == previous$rule_id & rules$rule_version == previous$rule_version, ]
      if (nrow(current) && !identical(as.list(current), as.list(previous))) {
        stop("Rule definition conflicts with saved ", current$rule_id, "@", current$rule_version, ".", call. = FALSE)
      }
    }
  }
  invisible(NULL)
}

# Input: resolved cohort with verified inputs in the current analysis scope.
# Returns wide owners with verified absolute derivatives and a long SHA-256
# source manifest. Historical counts remain attached to the original pins.
prepare_rerun_choices <- function(resolved) {
  kinds <- c("persistence_summary", "persistence_detail", "accuracy_summary", "accuracy_detail")
  owners <- resolved$scope$sessions
  manifest <- resolved$manifest[resolved$manifest$session %in% owners$session, ]
  for (i in seq_len(nrow(owners))) {
    owner <- owners[i, ]
    source <- manifest$session == owner$session
    present <- manifest$kind[source & !is.na(manifest$sha256)]
    can_generate <- all(c("block", "augmented") %in% present)
    if (!resolved$historical && can_generate) {
      prepared <- run_rerun_choice_producer(owner)
      index <- which(source & manifest$kind %in% kinds)
      output <- match(manifest$kind[index], prepared$kind)
      manifest$path[index] <- prepared$path[output]
      manifest$sha256[index] <- prepared$sha256[output]
    }
    index <- match(kinds, manifest$kind[source])
    rows <- manifest[source, ][index, ]
    digest <- context_switch_path_hashes(rows$path)
    verified <- (resolved$historical || can_generate) & !is.na(rows$sha256) & !is.na(digest) & rows$sha256 == digest
    owners[i, kinds] <- as.list(ifelse(verified, rows$path, NA_character_))
  }
  list(owners = owners, manifest = manifest)
}

# Input: one owner row with absolute block and augmented-trial paths. Returns
# four verified kind/path/SHA-256 rows from the Python source producer.
run_rerun_choice_producer <- function(owner) {
  uv <- unname(Sys.which("uv"))
  if (!nzchar(uv)) stop("uv is required to prepare choice inputs for ", owner$session, ".", call. = FALSE)
  args <- c("--no-cache", "--offline", "run", "--no-sync", "--directory", .rerun_repository, "python", "-B", "-m",
    "src.behavior_analysis.prepare_context_switch_choices", "--session", owner$session, "--block-csv", owner$input_csv,
    "--augmented-trial-csv", owner$augmented_csv, "--output-root", file.path(owner$processed_dir, "context_switch_choices"))
  output <- suppressWarnings(system2(uv, shQuote(args), stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(output, "status"))) {
    stop("Choice input preparation failed for ", owner$session, ":\n", paste(output, collapse = "\n"), call. = FALSE)
  }
  header <- which(output == "kind\tpath\tsha256")
  if (length(header) != 1L) stop("Missing choice producer manifest for ", owner$session, ".", call. = FALSE)
  parsed <- utils::read.delim(text = paste(output[seq.int(header, length(output))], collapse = "\n"),
    colClasses = "character", check.names = FALSE)
  kinds <- c("persistence_summary", "persistence_detail", "accuracy_summary", "accuracy_detail")
  if (nrow(parsed) != length(kinds) || !setequal(parsed$kind, kinds) ||
      !all(startsWith(parsed$path, "/")) || !identical(context_switch_path_hashes(parsed$path), parsed$sha256)) {
    stop("Choice producer paths or SHA-256 failed verification for ", owner$session, ".", call. = FALSE)
  }
  parsed
}

# Inputs: completed classifier, active rule and optional pilot ID. Returns
# the matching completed numerical exposure output, or creates it once.
run_rerun_order <- function(classifier, rule, pilot) {
  root <- file.path(classifier, "recorded_order")
  marker_hash <- unname(tts_cv_sha256(classifier, "complete.rds"))
  for (directory in list.dirs(root, full.names = TRUE, recursive = FALSE)) {
    marker <- read_choice_completion(directory, c("metadata.rds", "session_order_summary.rds"))
    metadata <- marker$metadata
    if (!is.null(metadata) && identical(metadata$source_marker_sha256, marker_hash) &&
        identical(as.list(metadata$rule), as.list(rule)) && identical(metadata$scope$type,
          if (is.null(pilot)) "cohort" else "session") &&
        identical(metadata$source_sha256, tts_cv_sha256(.rerun_directory, names(metadata$source_sha256)))) return(directory)
  }
  plot_tts_session_order(classifier, rule_id = rule$rule_id, rule_version = rule$rule_version,
    session_id = pilot, output_root = root, render = FALSE)
}

# Inputs: completed held-out and order paths and historical applicability.
# Returns a verified numerical robustness run for exactly those stage bytes.
run_rerun_robustness <- function(heldout, order, historical) {
  root <- dirname(heldout)
  directories <- list.dirs(root, full.names = TRUE, recursive = FALSE)
  for (directory in directories[startsWith(basename(directories), "context_switch_robustness_")]) {
    marker <- read_choice_completion(directory, c("metadata.rds", "tables.rds"))
    metadata <- marker$metadata
    if (is.null(metadata) || !identical(metadata$heldout_run, heldout) || !identical(metadata$order_run, order)) next
    # Pilot scopes never qualify for the documented historical omission.
    omit <- historical && identical(metadata$scope$type, "cohort")
    if (omit != (length(metadata$omitted_sessions) > 0L)) next
    if (identical(metadata$source_sha256, tts_cv_sha256(.rerun_repository, names(metadata$source_sha256))) &&
        identical(metadata$input_sha256, heldout_path_hashes(names(metadata$input_sha256)))) return(directory)
  }
  run_context_switch_robustness(heldout, order, historical = historical)
}

# Inputs: reference labels, prepared snapshot and resolved source rows,
# criterion output path, optional example override, and historical flag.
# Returns selected event evidence and model plot rows, or an unavailable reason.
prepare_rerun_example <- function(labels, snapshot, owners, criterion, override, historical) {
  blocks <- snapshot$cohort$blocks
  audit <- snapshot$cohort$audit
  data <- list()
  candidates <- owners$session[owners$session %in% labels$session[labels$label == "criterion-met"]]
  # A session without an earlier unmet partner cannot be used. Avoid opening
  # its trial detail, and stop gathering sources once the earliest example fits.
  starts <- sub("^.*_(\\d{4}-\\d{2}-\\d{2}_\\d{6})$", "\\1", labels$session, perl = TRUE)
  labels$session_start <- as.POSIXct(starts, format = "%Y-%m-%d_%H%M%S", tz = "UTC")
  candidates <- labels[labels$session %in% candidates, ]
  candidates <- candidates[order(candidates$session_start, candidates$mouse, candidates$session), ]
  if (!is.null(override)) candidates <- candidates[candidates$session == override[1L], ]
  example <- list(met_session = NULL, reason = "No earlier unmet session and later met session share an eligible worked example.")
  for (i in seq_len(nrow(candidates))) {
    owner <- owners[owners$session == candidates$session[i], ]
    earlier <- labels$mouse == owner$mouse & labels$label == "criterion-unmet" &
      labels$session_start < candidates$session_start[i]
    if (!any(earlier) || anyNA(owner[c("persistence_detail", "accuracy_detail")])) next
    owner_audit <- audit[audit$session == owner$session, ]
    owner_blocks <- blocks[blocks$session == owner$session, ]
    if (!nrow(owner_blocks)) next
    accuracy <- read_heldout_trials(owner$accuracy_detail, owner)
    persistence <- read_heldout_trials(owner$persistence_detail, owner)
    # Behavioral IDs are available even when the original file lacks timing columns.
    raw_columns <- names(utils::read.csv(owner$trial_csv, nrows = 0L))
    timing <- if (all(c("start_time", "choice_time") %in% raw_columns)) {
      read_engagement_trials(owner, owner_audit, owner_blocks, allow_historical_terminal = historical)
    }
    data[owner$session] <- list(list(accuracy = accuracy, persistence = persistence, timing = timing))
    sample_labels <- labels[labels$session == owner$session | earlier, ]
    example <- select_report_example(sample_labels, owner_blocks, data, override)
    if (!is.null(example$met_session)) break
    data <- list()
  }
  if (is.null(example$met_session)) {
    if (!is.null(override)) stop("The requested example lacks an eligible same-mouse pair and fitted block.", call. = FALSE)
    return(example)
  }
  index <- rerun_stage_csv(criterion, "session_results.csv")
  path <- index$result_path[match(example$met_session, index$session)]
  marker <- readRDS(file.path(criterion, "complete.rds"))
  if (!identical(tools::md5sum(path), marker$result_md5[path])) stop("The worked-session criterion result changed.", call. = FALSE)
  result <- readRDS(path)
  example$fit_path <- path
  example$fit_sha256 <- context_switch_path_hashes(path)
  example$accuracy_path <- owner$accuracy_detail
  example$persistence_path <- owner$persistence_detail
  example$accuracy_sha256 <- context_switch_path_hashes(owner$accuracy_detail)
  example$persistence_sha256 <- context_switch_path_hashes(owner$persistence_detail)
  example$trial_path <- owner$trial_csv
  example$trial_sha256 <- context_switch_path_hashes(owner$trial_csv)
  example$plot_rows <- criterion_session_plot_data(result)
  example
}

# Inputs: stage paths with verified rule definitions, full saved labels and
# comparison output root. Returns a completed numerical comparison directory.
prepare_rerun_comparison <- function(saved, labels, root) {
  reference <- saved$request$reference
  alternatives <- saved$request$compare
  script <- "context_switch_rule_comparison.R"
  revision <- tts_cv_sha256(.rerun_directory, script)
  # Compare the rule stages only. The choice of full reports affects graphics.
  stage_paths <- unique(unlist(lapply(saved$stages$rules, function(stage) stage[setdiff(names(stage), "robustness")]),
    use.names = FALSE))
  key <- list(reference = reference, alternatives = alternatives, rules = saved$rules,
    stage_marker_sha256 = saved$stage_marker_sha256[stage_paths], source_sha256 = revision)
  for (directory in list.dirs(root, full.names = TRUE, recursive = FALSE)) {
    marker <- read_choice_completion(directory, c("comparison.rds", script))
    if (!is.null(marker) && identical(marker$key, key)) return(directory)
  }
  first <- read_rerun_rule_tables(saved, reference, labels, include_robustness = FALSE)
  compared <- lapply(alternatives, function(rule) {
    second <- read_rerun_rule_tables(saved, rule, labels, include_robustness = FALSE)
    compare_context_switch_rules(first, second)
  })
  directory <- create_choice_comparison_directory(root)
  if (!file.copy(file.path(.rerun_directory, script), directory)) stop("Could not archive the rule comparison script.")
  files <- c("comparison.rds", script)
  saveRDS(compared, file.path(directory, "comparison.rds"))
  saveRDS(list(key = key, output_sha256 = tts_cv_sha256(directory, files)), file.path(directory, "complete.rds"))
  directory
}

# Input: a completed report directory and its saved configuration. Updates the
# per-snapshot and rule-selection Markdown pointer for the same scope only.
publish_rerun_latest <- function(output, saved) {
  rerun_verify_stage(output, c("run.rds", "REPORT.md", "sources.csv"))
  identity <- paste(c(saved$request$reference, saved$request$compare,
    paste0("full=", saved$request$full)), collapse = "+")
  # A simple file checksum gives a fixed-width directory key, including the
  # archived historical snapshot which has no new snapshot publication marker.
  root <- dirname(output)
  name <- tempfile(".latest-", tmpdir = root)
  on.exit(unlink(name))
  writeLines(saved$snapshot$directory, name)
  snapshot_key <- unname(heldout_path_hashes(name))
  writeLines(identity, name)
  rule_key <- unname(heldout_path_hashes(name))
  pointer_dir <- file.path(root, "latest", snapshot_key, rule_key)
  dir.create(pointer_dir, recursive = TRUE, showWarnings = FALSE)
  pointer <- file.path(pointer_dir, "LATEST.md")
  target <- file.path("..", "..", "..", basename(output), "REPORT.md")
  if (!file.exists(file.path(pointer_dir, target))) stop("Cannot link to the completed context-switch report.")
  writeLines(c("# Latest context-switch report", "", sprintf("[%s](%s)", saved$request$reference, target)), name)
  if (!file.rename(name, pointer)) stop("Could not update the latest report pointer.", call. = FALSE)
  invisible(pointer)
}

if (sys.nframe() == 0L) {
  result <- run_context_switch_rerun(parse_context_switch_rerun_args())
  if (is.list(result)) {
    cat("Cohort:", result$cohort, "\n")
    print(result$roster, row.names = FALSE)
    print(result$status, row.names = FALSE)
    print(result$rules, row.names = FALSE)
    if (nrow(result$unresolved)) print(result$unresolved, row.names = FALSE)
    if (!is.null(result$changes)) print(result$changes)
    if (!is.null(result$pilot)) cat("Cohort prediction is skipped for a single-session pilot.\n") else
      if (isTRUE(result$cv$feasible)) cat("Cohort prediction folds are feasible.\n") else
        print(result$cv$support[result$cv$support$limiting, ], row.names = FALSE)
  } else cat(file.path(result, "REPORT.md"), "\n")
}
