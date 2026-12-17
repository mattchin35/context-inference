# Publish the reproducible choice summaries and preliminary paired inference.
.choice_runner_file <- NULL
for (.choice_runner_frame in rev(sys.frames())) {
  if (!is.null(.choice_runner_frame$ofile)) {
    .choice_runner_file <- .choice_runner_frame$ofile
    break
  }
}
if (is.null(.choice_runner_file)) {
  .choice_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.choice_runner_file)) .choice_runner_file <- gsub("~+~", " ", .choice_runner_file, fixed = TRUE)
}
.choice_runner_directory <- dirname(normalizePath(.choice_runner_file, mustWork = TRUE))
.choice_runner_root <- dirname(dirname(.choice_runner_directory))
source(file.path(.choice_runner_directory, "context_switch_choice_counts.R"), local = TRUE)
source(file.path(.choice_runner_directory, "context_switch_choice_summaries.R"), local = TRUE)
source(file.path(.choice_runner_directory, "tts_session_classification.R"), local = TRUE)
rm(.choice_runner_file, .choice_runner_frame)

# Inputs: completed classification directory, pinned roster CSV, output root;
# optional full session ID, exact rule ID/version, positive worker count,
# logical flags and verified owner paths keyed by mouse and session.
# Returns an absolute completed run directory, or a read-only plan on dry run.
run_context_switch_choice_comparison <- function(classification_run, roster_path, output_root,
                                                 session_id = NULL, rule_id = "fitted_primary",
                                                 workers = NULL, dry_run = FALSE, rerun = FALSE,
                                                 rule_version = "1", resolved_roster = NULL) {
  for (flag in list(dry_run, rerun)) {
    if (!is.logical(flag) || length(flag) != 1L || is.na(flag)) stop("dry_run and rerun must be logical scalars.")
  }
  plan <- plan_choice_comparison(classification_run, roster_path, output_root, session_id, rule_id, workers,
                                 rule_version, resolved_roster)
  if (dry_run) return(plan)
  started <- proc.time()[["elapsed"]]
  directories <- if (dir.exists(plan$output_root)) rev(sort(list.dirs(plan$output_root, full.names = TRUE, recursive = FALSE))) else character()
  cached <- find_choice_count_cache(directories, plan)
  collected <- collect_choice_counts(plan$roster, cached, plan$roster_sha256, plan$workers)
  key <- list(version = "context_switch_choice_comparison_v2", r_version = R.version.string,
              classification_run = plan$classification_run,
              classification_marker_sha256 = plan$classification_marker_sha256, roster_path = plan$roster_path,
              scope = plan$scope, rule_id = plan$rule_id, rule_version = plan$rule_version, rule = plan$rule,
              counts_identity = collected$identity, source_manifest = collected$manifest,
              source_sha256 = tts_cv_sha256(.choice_runner_root, choice_comparison_sources()))
  if (!rerun) {
    required <- c("metadata.rds", "mouse_estimates.rds", "inference.csv", "inference_tables.rds")
    for (directory in directories) {
      marker <- read_choice_completion(directory, required)
      if (!is.null(marker) && identical(marker$cache_key, key) &&
          !is.null(read_choice_completion(directory, names(marker$output_sha256)))) return(directory)
    }
  }
  directory <- create_choice_comparison_directory(plan$output_root)
  tryCatch(publish_choice_comparison(directory, plan, key, collected, started), error = function(failure) {
    append_tts_cv_log(directory, paste("Choice comparison failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Inputs: completed output path and required relative paths. Returns the parsed
# marker if all specified file hashes match, or NULL for incomplete/stale data.
read_choice_completion <- function(directory, required) {
  tryCatch({
    marker <- readRDS(file.path(directory, "complete.rds"))
    digests <- marker$output_sha256
    if (!is.character(digests) || !all(required %in% names(digests)) || anyDuplicated(names(digests)) ||
        any(grepl("(^/|(^|/)\\.\\.(/|$))", required)) ||
        !identical(digests[required], tts_cv_sha256(directory, required))) return(NULL)
    marker
  }, error = function(failure) NULL, warning = function(failure) NULL)
}

# Inputs: same paths and scope as the runner. Validates classification bytes,
# pinned roster and exact scoped rule membership. Returns an in-memory plan.
plan_choice_comparison <- function(classification_run, roster_path, output_root, session_id, rule_id, workers,
                                   rule_version = "1", resolved_roster = NULL) {
  classification_run <- absolute_tts_cv_path(classification_run, must_exist = TRUE)
  roster_path <- absolute_tts_cv_path(roster_path, must_exist = TRUE)
  marker_sha <- tts_cv_sha256(classification_run, "complete.rds")[[1L]]
  marker <- read_choice_completion(classification_run, c("metadata.rds", "labels.rds"))
  if (is.null(marker)) stop("Classification run is incomplete or its labels have changed.")
  classification <- readRDS(file.path(classification_run, "metadata.rds"))
  rule <- outcome_rule_definition(classification, rule_id, rule_version)
  roster_sha <- tts_cv_sha256(dirname(roster_path), basename(roster_path))[[1L]]
  if (!identical(classification$cache_key, marker$cache_key)) stop("Classification metadata and completion marker disagree.")
  if (!identical(unname(classification$roster_sha256), roster_sha)) stop("Pinned roster digest disagrees with classification.")
  roster <- read_tts_cv_csv(roster_path, c(mouse = "character", session = "character", input_csv = "character"))
  validate_tts_cv_roster(roster)
  if (!is.null(session_id)) {
    validate_tts_cv_ids(session_id, "choice session_id")
    if (length(session_id) != 1L || sum(roster$session == session_id) != 1L) stop("Choose one full session ID in the pinned roster.")
    roster <- roster[roster$session == session_id, , drop = FALSE]
  }
  roster <- resolve_outcome_roster(roster, resolved_roster)
  scope <- list(type = if (is.null(session_id)) "cohort" else "session", sessions = roster[c("mouse", "session")])
  if (!is.data.frame(classification$scope$sessions) ||
      nrow(merge(scope$sessions, classification$scope$sessions, by = c("mouse", "session"))) != nrow(roster)) {
    stop("Classification scope does not cover the selected sessions.")
  }
  labels <- readRDS(file.path(classification_run, "labels.rds"))
  validate_tts_cv_columns(labels, c("mouse", "session", "rule_id", "rule_version", "label"), "classification labels")
  labels <- merge(scope$sessions, labels[which(labels$rule_id == rule_id &
                         as.character(labels$rule_version) == rule_version), ], by = c("mouse", "session"))
  if (nrow(labels) != nrow(roster) || anyDuplicated(labels[c("mouse", "session")]) ||
      anyNA(labels$label) || any(!labels$label %in% c(choice_labels, "unavailable"))) {
    stop("Exactly one valid rule label is required per scoped session.")
  }
  labels$rule_version <- as.character(labels$rule_version)
  if (is.null(workers)) {
    workers <- parallel::detectCores()
    if (is.na(workers)) workers <- 1L
  }
  if (!is.numeric(workers) || length(workers) != 1L || !is.finite(workers) || workers < 1 || workers != floor(workers)) {
    stop("workers must be a positive integer.")
  }
  if (!identical(marker_sha, tts_cv_sha256(classification_run, "complete.rds")[[1L]]) ||
      is.null(read_choice_completion(classification_run, c("metadata.rds", "labels.rds"))) ||
      !identical(roster_sha, tts_cv_sha256(dirname(roster_path), basename(roster_path))[[1L]])) {
    stop("The classification or roster changed while planning. Retry with stable files.")
  }
  list(classification_run = classification_run, classification_marker_sha256 = marker_sha,
       roster = roster, roster_path = roster_path, roster_sha256 = roster_sha, scope = scope,
       rule_id = rule_id, rule_version = rule_version, rule = rule, labels = labels,
       workers = min(workers, nrow(roster)), output_root = absolute_tts_cv_path(output_root))
}

# Inputs: verified classifier metadata and exact character ID/version.
# Returns one canonical rule row. Archived classifiers used the built-in rules.
outcome_rule_definition <- function(metadata, rule_id, rule_version) {
  rules <- metadata$rules
  if (is.null(rules)) rules <- tts_expanded_session_rules()
  select_tts_rule(rules, rule_id, rule_version)
}

# Inputs: scoped frozen owner rows and optional verified resolved owner rows.
# Returns the frozen rows in the same order with resolved columns overlaid.
resolve_outcome_roster <- function(frozen, resolved) {
  if (is.null(resolved)) return(frozen)
  validate_tts_cv_roster(resolved)
  keys <- c("mouse", "session")
  owner <- function(rows) do.call(paste, c(rows[keys], sep = "\r"))
  index <- match(owner(frozen), owner(resolved))
  if (anyNA(index)) stop("Resolved roster does not cover the scoped mouse and session owners.", call. = FALSE)
  columns <- setdiff(names(resolved), keys)
  frozen[columns] <- resolved[index, columns, drop = FALSE]
  frozen
}

# Input: prior directories newest first and in-memory plan. Returns a validated
# cached collector object for the same roster/scope, or NULL. Collector checks
# the current source manifest and refreshes individual changed session outcomes.
find_choice_count_cache <- function(directories, plan) {
  for (directory in directories) {
    marker <- read_choice_completion(directory, "choice_counts.rds")
    if (!is.null(marker) && identical(marker$cache_key$scope, plan$scope) &&
        identical(marker$cache_key$counts_identity$roster_sha256, plan$roster_sha256)) {
      return(readRDS(file.path(directory, "choice_counts.rds")))
    }
  }
  NULL
}

# Input: none. Returns repository-relative source file paths for the snapshot.
choice_comparison_sources <- function() {
  plotting <- "src/Rcode/plot_context_switch_choice_comparison.R"
  c(file.path("src/Rcode", c("run_context_switch_choice_comparison.R", "context_switch_choice_counts.R",
      "context_switch_choice_summaries.R", "context_switch_paired_inference.R", "tts_session_classification.R",
      tts_cv_source_names())),
    if (file.exists(file.path(.choice_runner_root, plotting))) plotting,
    file.path("src/behavior_analysis", c("verify_context_switch_choice_counts.py", "switch_persistence.py", "project_utils.py")),
    "pyproject.toml", "uv.lock")
}

# Input: absolute writable output root. Returns an exclusively created dated
# directory path, using a suffix for same-second runs.
create_choice_comparison_directory <- function(output_root) {
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  base <- file.path(output_root, paste0("context_switch_choice_comparison_", format(Sys.time(), "%Y-%m-%d_%H%M%S")))
  for (index in 0:999) {
    candidate <- paste0(base, if (index) sprintf("_%03d", index))
    if (dir.create(candidate, showWarnings = FALSE)) return(candidate)
    if (!dir.exists(candidate)) break
  }
  stop("Could not create a choice comparison run directory in ", output_root)
}

# Inputs: run path, validated plan, cache key, collector result and elapsed
# clock start (seconds). Saves keyed source, count, estimate and inference tables,
# script snapshot and metadata. Publishes the integrity marker last. Returns NULL.
publish_choice_comparison <- function(directory, plan, key, collected, started) {
  append_tts_cv_log(directory, paste("Started", key$version, "rule", plan$rule_id, "version", plan$rule_version,
                                    "with", plan$workers, "session workers"),
                    paste("Sessions", paste(plan$scope$sessions$session, collapse = ", ")))
  scripts <- file.path("scripts", names(key$source_sha256))
  for (index in seq_along(scripts)) {
    destination <- file.path(directory, scripts[index])
    dir.create(dirname(destination), recursive = TRUE, showWarnings = FALSE)
    if (!file.copy(file.path(.choice_runner_root, names(key$source_sha256)[index]), destination)) {
      stop("Could not archive ", names(key$source_sha256)[index])
    }
  }
  if (!identical(unname(tts_cv_sha256(directory, scripts)), unname(key$source_sha256))) stop("Archived comparison source changed.")
  summaries <- summarize_context_switch_choices(collected$counts, plan$labels, plan$roster, plan$rule_id, plan$rule_version)
  saveRDS(collected, file.path(directory, "choice_counts.rds"))
  estimates_path <- file.path(directory, "mouse_estimates.rds")
  save_choice_mouse_estimates(summaries$mouse_estimates, estimates_path)
  inference <- infer_context_switch_choices(estimates_path, plan$rule_id, plan$rule_version)
  save_tts_cv_rds(inference, file.path(directory, "inference_tables.rds"))
  tables <- c(list(choice_counts = collected$counts, choice_sources = collected$manifest, labels = plan$labels), summaries, inference)
  csv_paths <- paste0(names(tables), ".csv")
  for (index in seq_along(tables)) utils::write.csv(tables[[index]], file.path(directory, csv_paths[index]), row.names = FALSE, na = "")

  membership <- table(factor(plan$labels$label, levels = c(choice_labels, "unavailable")))
  membership_by_mouse <- as.data.frame.matrix(table(plan$labels$mouse, factor(plan$labels$label, levels = names(membership))))
  metadata <- list(generator = "run_context_switch_choice_comparison", version = key$version,
    r_version = key$r_version, rule_id = plan$rule_id, rule_version = plan$rule_version, rule = plan$rule,
    rule_definition = if (plan$rule_id == "fitted_primary" && plan$rule_version == "1")
      "Additive M3 at lambda.min. Criterion met requires |B| < 0.5, A <= 4, and residual IQR <= 3.",
    classification_run = plan$classification_run, classification_marker_sha256 = plan$classification_marker_sha256,
    roster_path = plan$roster_path, roster_sha256 = plan$roster_sha256, scope = plan$scope,
    count_source_manifest = collected$manifest, membership = membership, membership_by_mouse = membership_by_mouse,
    units = list(mean = "proportion", sd = "proportion", difference_pp = "percentage points", blocks = "count"),
    inference_family_size = if (!is.null(inference)) setNames(rep(5L, 2L), choice_outcomes),
    inference_methods = if (!is.null(inference)) choice_inference_methods(),
    signed_rank_zero_tolerance_pp = if (!is.null(inference)) 1e-12,
    sign_tie_tolerance_pp = 1e-12, workers = plan$workers, seed = NULL, cache_key = key)
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  unsupported <- collected$counts[collected$counts$source_status == "unavailable", ]
  verified <- collected$counts[collected$counts$source_status == "verified_detail", ]
  if (nrow(unsupported)) append_tts_cv_log(directory, paste("Unavailable choice cells",
    unique(paste(unsupported$session, unsupported$outcome, unsupported$reason, sep = " | "))))
  if (nrow(verified)) append_tts_cv_log(directory, paste("Verified choice cell", verified$session,
    verified$outcome, verified$stratum, verified$position, verified$reason, sep = " | "))
  append_tts_cv_log(directory, paste("Completed in", round(proc.time()[["elapsed"]] - started, 2), "seconds"))
  summary <- c("# Context-switch choice comparison", "", sprintf("Working rule `%s` version `%s`.", plan$rule_id, plan$rule_version),
    sprintf("Compared whole-session choice outcomes in %d sessions from %d mice.", nrow(plan$roster), length(unique(plan$roster$mouse))),
    paste(sprintf("%s %d", names(membership), as.integer(membership)), collapse = ", "),
    sprintf("%d outcome summary files were missing. %d count cells were unavailable.",
            sum(is.na(collected$manifest$summary_sha256)), nrow(unsupported)),
    "The label and switch persistence share first-correct events. The comparisons describe preliminary associations.",
    if (!is.null(inference)) describe_choice_inference(inference$inference),
    "", "## Sessions", "", paste0("- ", plan$scope$sessions$session), "", "## Scripts", "", paste0("- ", scripts))
  writeLines(summary, file.path(directory, "SUMMARY.md"))
  output_files <- c("choice_counts.rds", "mouse_estimates.rds", "inference_tables.rds", "metadata.rds",
                    "run.log", "SUMMARY.md", csv_paths, scripts)
  save_tts_cv_rds(list(cache_key = key, output_sha256 = tts_cv_sha256(directory, output_files)), file.path(directory, "complete.rds"))
}

# Input: none. Returns the two-sided test definitions and output column map.
# Zero and tie tolerances, in percentage points, are recorded in run metadata.
choice_inference_methods <- function() {
  list(primary = list(method = "paired t-test", alternative = "two.sided", adjustment = "holm",
                      p_raw = "p_t_raw", p_holm = "p_t_holm", p_bonferroni = "p_t_bonferroni"),
       secondary = list(method = "exact Wilcoxon signed-rank test", alternative = "two.sided",
                        p_raw = "p_wilcoxon_raw", p_holm = "p_wilcoxon_holm", p_bonferroni = "p_wilcoxon_bonferroni"),
       historical_sign = list(method = "exact sign test", alternative = "two.sided", p_raw = "p_raw", p_holm = "p_holm"))
}

# Input: primary inference table with effects in percentage points. Returns
# Markdown lines describing the four-choice means, intervals and paired tests.
describe_choice_inference <- function(inference) {
  methods <- c("The December 14 review used a two-sided exact sign test for consistency of direction. Its results are `p_raw` and `p_holm`.",
               "The primary two-sided paired t-test tests the mean within-mouse change. The primary adjusted p-value is `p_t_holm`.",
               "The secondary test uses two-sided exact Wilcoxon signed ranks. See `p_wilcoxon_raw`, `p_wilcoxon_holm`, and `p_wilcoxon_bonferroni`.",
               "Ordinary Bonferroni for the paired t-test is `p_t_bonferroni`. Each method adjusts over five planned contrasts per outcome.",
               "Pointwise 95% t intervals describe the mean change in percentage points conditional on the session labels. They assume independent mice and approximately normal paired differences.")
  if (all(inference$n_paired == 0L)) {
    return(c(methods, "No mouse had both groups at any primary contrast. Paired estimates and tests are unavailable."))
  }
  average <- inference[inference$contrast == "average", ]
  outcomes <- c(switch_persistence = "Previous-side choice probability", post_first_correct_accuracy = "Correct choice probability")
  lines <- character(nrow(average))
  for (index in seq_len(nrow(average))) {
    row <- average[index, , drop = FALSE]
    outcome <- outcomes[[row$outcome]]
    if (row$n_paired == 0L) {
      lines[index] <- sprintf("%s had no mice paired at all four choices.", outcome)
      next
    }
    effect <- sprintf("Across choices 1-4, %s differed by %+.2f percentage points in criterion-met sessions (%d paired mice).",
                      tolower(outcome), row$mean_pp, row$n_paired)
    primary <- if (is.finite(row$p_t_holm)) {
      sprintf("Pointwise 95%% CI %+.2f to %+.2f percentage points. Paired t Holm p = %s.",
              row$ci_lower_pp, row$ci_upper_pp, format.pval(row$p_t_holm, digits = 3))
    } else paste0("Paired t and its interval are unavailable (", gsub("_", " ", row$t_reason, fixed = TRUE), ").")
    secondary <- if (is.finite(row$p_wilcoxon_holm)) {
      paste0("Exact Wilcoxon Holm p = ", format.pval(row$p_wilcoxon_holm, digits = 3), ".")
    } else "Exact Wilcoxon inference is unavailable."
    lines[index] <- paste(effect, primary, secondary)
  }
  c(methods, lines)
}

# Input: commandArgs via --classification-run, --roster and --output-root;
# optional --session-id, --rule-id, --rule-version, --workers and logical flags. Prints output.
main_context_switch_choice_comparison <- function(arguments = commandArgs(trailingOnly = TRUE)) {
  names <- c("--classification-run" = "classification_run", "--roster" = "roster_path", "--output-root" = "output_root",
             "--session-id" = "session_id", "--rule-id" = "rule_id", "--rule-version" = "rule_version", "--workers" = "workers",
             "--dry-run" = "dry_run", "--rerun" = "rerun")
  options <- list()
  while (length(arguments)) {
    flag <- arguments[1L]
    if (!flag %in% names(names) || names[[flag]] %in% names(options)) stop("Unknown or duplicate option ", flag)
    if (flag %in% c("--dry-run", "--rerun")) {
      options[[names[[flag]]]] <- TRUE
      arguments <- arguments[-1L]
    } else {
      if (length(arguments) < 2L || startsWith(arguments[2L], "--")) stop("Missing value for ", flag)
      options[[names[[flag]]]] <- if (flag == "--workers") as.numeric(arguments[2L]) else arguments[2L]
      arguments <- arguments[-c(1L, 2L)]
    }
  }
  if (!all(c("classification_run", "roster_path", "output_root") %in% names(options))) {
    stop("Specify --classification-run, --roster and --output-root.")
  }
  result <- do.call(run_context_switch_choice_comparison, options)
  if (is.list(result)) print(result$scope) else cat(result, "\n", sep = "")
}

if (sys.nframe() == 0L) main_context_switch_choice_comparison()
