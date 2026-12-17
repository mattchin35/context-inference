# Exercise the sourceable comparison runner, frozen joins and cache boundary.

# Inputs: module, writable directory, synthetic roster and label strings.
# Returns a completed synthetic classifier directory with recorded output hashes.
write_choice_classifier_fixture <- function(module, directory, roster, labels, roster_sha) {
  dir.create(directory)
  scope <- list(type = if (nrow(roster) == 1L) "session" else "cohort", sessions = roster[c("mouse", "session")])
  identity <- list(scope = scope, labels = labels)
  table <- transform(roster[scope$sessions |> names()], rule_id = "fitted_primary", rule_version = "1", label = labels)
  saveRDS(table, file.path(directory, "labels.rds"))
  saveRDS(list(cache_key = identity, roster_sha256 = roster_sha, scope = scope,
               rule_id = "fitted_primary", rule_version = "1"), file.path(directory, "metadata.rds"))
  saveRDS(list(cache_key = identity, output_sha256 = module$tts_cv_sha256(directory, c("labels.rds", "metadata.rds"))),
          file.path(directory, "complete.rds"))
  directory
}

# Inputs: expression and expected error text regex. Fails if it did not occur.
expect_choice_runner_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Args: module and completed choice run path. Returns its inference table after
# checking v2 provenance, method mappings, and the archived calculation source.
check_choice_v2_publication <- function(module, directory) {
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  marker <- readRDS(file.path(directory, "complete.rds"))
  shared <- file.path("src", "Rcode", "context_switch_paired_inference.R")
  archived <- file.path("scripts", shared)
  methods <- metadata$inference_methods
  stopifnot(identical(metadata$version, "context_switch_choice_comparison_v2"),
            identical(metadata$r_version, R.version.string), identical(metadata$cache_key$r_version, R.version.string),
            identical(metadata$cache_key, marker$cache_key), shared %in% names(metadata$cache_key$source_sha256),
            file.exists(file.path(directory, archived)),
            identical(marker$output_sha256[archived], module$tts_cv_sha256(directory, archived)),
            identical(methods$primary$p_raw, "p_t_raw"), identical(methods$primary$p_holm, "p_t_holm"),
            identical(methods$primary$p_bonferroni, "p_t_bonferroni"),
            identical(methods$secondary$p_raw, "p_wilcoxon_raw"), identical(methods$secondary$p_holm, "p_wilcoxon_holm"),
            identical(methods$secondary$p_bonferroni, "p_wilcoxon_bonferroni"),
            identical(methods$historical_sign$p_raw, "p_raw"), identical(methods$historical_sign$p_holm, "p_holm"))
  inference <- utils::read.csv(file.path(directory, "inference.csv"))
  fields <- c("p_raw", "p_holm", "p_t_raw", "p_t_holm", "p_t_bonferroni", "p_wilcoxon_raw", "p_wilcoxon_holm", "p_wilcoxon_bonferroni")
  summary <- paste(readLines(file.path(directory, "SUMMARY.md")), collapse = " ")
  stopifnot(nrow(inference) == 10L, all(fields %in% names(inference)), all(inference$family_size == 5L),
            grepl("paired t", summary, ignore.case = TRUE), grepl("Holm", summary, ignore.case = TRUE),
            grepl("signed.rank|Wilcoxon", summary, ignore.case = TRUE), grepl("Bonferroni", summary, ignore.case = TRUE),
            grepl("sign test", summary, ignore.case = TRUE), grepl("p_t_holm", summary, fixed = TRUE),
            grepl("p_raw", summary, fixed = TRUE), grepl("p_holm", summary, fixed = TRUE))
  inference
}

# Create a self-consistent older cache fixture in a test-owned run directory.
# Args: module, directory path, version and optional R-version strings.
# Returns NULL after rehashing metadata and the legacy numeric table.
rewrite_choice_cache_fixture <- function(module, directory, version, r_version = NULL) {
  marker <- readRDS(file.path(directory, "complete.rds"))
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  metadata$version <- metadata$cache_key$version <- version
  metadata$r_version <- metadata$cache_key$r_version <- r_version
  if (version == "context_switch_choice_comparison_v1") {
    metadata$inference_methods <- NULL
    path <- file.path(directory, "inference.csv")
    inference <- utils::read.csv(path)
    inference <- inference[seq_len(match("p_holm", names(inference)))]
    utils::write.csv(inference, path, row.names = FALSE, na = "")
  }
  saveRDS(metadata, file.path(directory, "metadata.rds"))
  marker$cache_key <- metadata$cache_key
  marker$output_sha256 <- module$tts_cv_sha256(directory, names(marker$output_sha256))
  saveRDS(marker, file.path(directory, "complete.rds"))
  stopifnot(!is.null(module$read_choice_completion(directory, names(marker$output_sha256))))
  invisible(NULL)
}

# Args: module, writable path, label/roster paths, and one scoped session ID.
# Returns NULL. A forbidden-refresh stub proves reusable counts were loaded.
test_choice_v2_cache_migration <- function(module, path, labels, roster_path, session_id) {
  output <- file.path(path, "test cache migrations")
  run <- module$run_context_switch_choice_comparison
  first <- run(labels, roster_path, output, session_id = session_id)
  legacy <- "context_switch_choice_comparison_v1"
  current <- "context_switch_choice_comparison_v2"
  counts <- readRDS(file.path(first, "choice_counts.rds"))
  rewrite_choice_cache_fixture(module, first, legacy)
  original_collector <- module$collect_one_choice_summary
  on.exit(module$collect_one_choice_summary <- original_collector)
  module$collect_one_choice_summary <- function(...) stop("attempted to recollect a validated outcome")
  migrated <- run(labels, roster_path, output, session_id = session_id)
  stopifnot(!identical(migrated, first), identical(counts, readRDS(file.path(migrated, "choice_counts.rds"))))
  check_choice_v2_publication(module, migrated)

  rewrite_choice_cache_fixture(module, migrated, current, r_version = "R version 4.0.0 (synthetic cache fixture)")
  previous <- tools::md5sum(file.path(migrated, c("metadata.rds", "inference.csv", "complete.rds")))
  refreshed <- run(labels, roster_path, output, session_id = session_id)
  stopifnot(!refreshed %in% c(first, migrated), identical(counts, readRDS(file.path(refreshed, "choice_counts.rds"))),
            identical(refreshed, run(labels, roster_path, output, session_id = session_id)))
  check_choice_v2_publication(module, refreshed)
  forced <- run(labels, roster_path, output, session_id = session_id, rerun = TRUE)
  stopifnot(!forced %in% c(first, migrated, refreshed), identical(counts, readRDS(file.path(forced, "choice_counts.rds"))),
            identical(previous, tools::md5sum(names(previous))))
  invisible(NULL)
}

# Args: module, synthetic fixture paths and completed run. Returns NULL.
# Check checkout and archived runner source resolution via absolute CLI paths.
test_choice_v2_runner_cli <- function(module, path, labels, roster_path, session_id, run_dir) {
  relative <- file.path("src", "Rcode", "run_context_switch_choice_comparison.R")
  scripts <- c(file.path(module$.choice_runner_root, relative), file.path(run_dir, "scripts", relative))
  output <- file.path(path, "cli dry-run output")
  for (script in scripts) {
    args <- c("--vanilla", script, "--classification-run", labels, "--roster", roster_path,
              "--output-root", output, "--session-id", session_id, "--dry-run")
    response <- system2(file.path(R.home("bin"), "Rscript"), shQuote(args), stdout = TRUE, stderr = TRUE)
    stopifnot(is.null(attr(response, "status")), any(grepl(session_id, response, fixed = TRUE)), !file.exists(output))
  }
  plot_script <- file.path(run_dir, "scripts", "src", "Rcode", "plot_context_switch_choice_comparison.R")
  response <- system2(file.path(R.home("bin"), "Rscript"), shQuote(c("--vanilla", plot_script, "--run-dir", run_dir)),
                      stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(response, "status")), file.exists(file.path(run_dir, "figures", "choice_comparison_cohort.png")))
  invisible(NULL)
}

# Args: module and scratch path. Returns NULL after saving an estimable paired
# persistence result and a constant nonzero accuracy contrast with valid ranks.
test_choice_v2_cohort_summary <- function(module, path) {
  roster <- data.frame(mouse = rep(c("CT990", "CT991"), each = 2L),
                       session = paste0(rep(c("CT990", "CT991"), each = 2L), "_2026-06-", 10:13, "_101100"))
  roster$input_csv <- file.path(path, paste0(roster$session, "_block_performance.csv"))
  roster_path <- file.path(path, "paired_session_paths.csv")
  utils::write.csv(roster, roster_path, row.names = FALSE)
  roster_sha <- module$tts_cv_sha256(path, basename(roster_path))[[1L]]
  labels <- write_choice_classifier_fixture(module, file.path(path, "paired fixture labels"), roster,
                                             rep(c("criterion-met", "criterion-unmet"), 2L), roster_sha)
  stays <- rbind(c(8, 6, 4, 2, 0), c(5, 3, 2, 1, 0), c(9, 8, 7, 6, 0), c(3, 2, 1, 1, 0))
  for (index in seq_len(nrow(roster))) {
    stem <- sub("_block_performance.csv$", "", roster$input_csv[index])
    persistence <- data.frame(switch_group = rep(c("combined", "L_to_R"), each = 5L),
                              choice_trial_after_switch = 1:5, n_stay = rep(stays[index, ], 2L),
                              n_blocks = rep(c(10, stays[index, 1:4]), 2L))
    per_side <- if (index %% 2L) 3L else 2L
    accuracy <- data.frame(correct_group = rep(c("combined", "left", "right"), each = 5L),
                           choice_trial_after_first_correct = 0:4,
                           n_correct = c(8L, rep(2L * per_side, 4L), rep(c(4L, rep(per_side, 4L)), 2L)),
                           n_blocks = rep(c(8L, 4L, 4L), each = 5L))
    utils::write.csv(persistence, paste0(stem, "_switch_persistence_summary.csv"), row.names = FALSE)
    utils::write.csv(accuracy, paste0(stem, "_post_first_correct_accuracy_summary.csv"), row.names = FALSE)
  }
  directory <- module$run_context_switch_choice_comparison(labels, roster_path, file.path(path, "paired fixture run"))
  inference <- check_choice_v2_publication(module, directory)
  average <- inference[inference$contrast == "average", ]
  persistence <- average[average$outcome == "switch_persistence", ]
  accuracy <- average[average$outcome == "post_first_correct_accuracy", ]
  stopifnot(all(average$n_paired == 2L), is.finite(persistence$p_t_holm), is.finite(persistence$ci_lower_pp),
            accuracy$mean_pp == 25, is.na(accuracy$p_t_holm), accuracy$p_wilcoxon_raw == 0.5)
  summary <- paste(readLines(file.path(directory, "SUMMARY.md")), collapse = " ")
  stopifnot(grepl("percentage points", summary, fixed = TRUE), grepl("95%", summary, fixed = TRUE),
            grepl("previous.side|persistence", summary, ignore.case = TRUE), grepl("correct choice|accuracy", summary, ignore.case = TRUE),
            grepl("25\\.00", summary), grepl("unavailable|not estimable", summary, ignore.case = TRUE))
  invisible(NULL)
}

# Inputs: module and a writable absolute directory. Returns NULL after
# validating scope, reuse, source invalidation and lossless published tables.
test_choice_comparison_runner <- function(module, path) {
  roster <- data.frame(mouse = c("CT999", "CT999"), session = c("CT999_2026-06-01_101100", "CT999_2026-06-02_101200"))
  roster$input_csv <- file.path(path, paste0(roster$session, "_block_performance.csv"))
  roster_path <- file.path(path, "session_paths.csv")
  utils::write.csv(roster, roster_path, row.names = FALSE)
  roster_sha <- module$tts_cv_sha256(path, "session_paths.csv")[[1L]]
  # First session has one switch choice plus support through accuracy position 4.
  stem <- sub("_block_performance.csv$", "", roster$input_csv[1L])
  write_persistence <- function(n_stay) {
    positions <- if (n_stay == 0L) 1L else 1:2
    csv <- data.frame(switch_group = rep(c("combined", "L_to_R"), each = length(positions)),
                      choice_trial_after_switch = positions, n_stay = rep(c(n_stay, 0L)[positions], 2L),
                      n_blocks = 1L)
    utils::write.csv(csv, paste0(stem, "_switch_persistence_summary.csv"), row.names = FALSE)
  }
  write_persistence(0L)
  accuracy <- data.frame(correct_group = rep(c("combined", "left", "right"), each = 5L),
                         choice_trial_after_first_correct = 0:4, n_correct = rep(c(2L, 1L, 1L), each = 5L),
                         n_blocks = rep(c(2L, 1L, 1L), each = 5L))
  utils::write.csv(accuracy, paste0(stem, "_post_first_correct_accuracy_summary.csv"), row.names = FALSE)

  pilot_labels <- write_choice_classifier_fixture(module, file.path(path, "pilot labels"), roster[1, ],
                                                  "criterion-met", roster_sha)
  cohort_labels <- write_choice_classifier_fixture(module, file.path(path, "cohort labels"), roster,
                                                   c("criterion-met", "criterion-unmet"), roster_sha)
  swapped_labels <- write_choice_classifier_fixture(module, file.path(path, "swapped labels"), roster,
                                                    c("criterion-unmet", "criterion-met"), roster_sha)
  output <- file.path(path, "comparison output")
  run <- module$run_context_switch_choice_comparison
  id <- roster$session[1L]
  planned <- run(pilot_labels, roster_path, output, session_id = id, dry_run = TRUE)
  stopifnot(identical(planned$scope$sessions$session, id), !file.exists(output))
  expect_choice_runner_error(run(pilot_labels, roster_path, output), "label|scope")
  expect_choice_runner_error(run(cohort_labels, roster_path, output, session_id = "unknown"), "session")

  pilot <- run(pilot_labels, roster_path, output, session_id = id)
  from_cohort <- run(cohort_labels, roster_path, output, session_id = id)
  tables <- c("choice_counts.rds", "choice_counts.csv", "choice_sources.csv", "session_estimates.csv",
              "mouse_estimates.rds", "mouse_estimates.csv", "cohort_estimates.csv", "paired_mouse_estimates.csv",
              "inference.csv", "mouse_differences.csv", "metadata.rds", "run.log", "SUMMARY.md", "complete.rds")
  stopifnot(all(file.exists(file.path(pilot, tables))), identical(pilot, run(pilot_labels, roster_path, output, session_id = id)),
            identical(readRDS(file.path(pilot, "mouse_estimates.rds")), readRDS(file.path(from_cohort, "mouse_estimates.rds"))))
  inference <- check_choice_v2_publication(module, pilot)
  stopifnot(nrow(inference) == 10L, all(inference$n_paired == 0L), all(is.na(inference$p_holm)),
            all(is.na(inference$p_t_raw) & is.na(inference$p_wilcoxon_raw)))
  test_choice_v2_runner_cli(module, path, pilot_labels, roster_path, id, pilot)
  test_choice_v2_cache_migration(module, path, pilot_labels, roster_path, id)

  swapped <- run(swapped_labels, roster_path, output, session_id = id)
  stopifnot(identical(readRDS(file.path(pilot, "choice_counts.rds")), readRDS(file.path(swapped, "choice_counts.rds"))))
  mouse <- readRDS(file.path(swapped, "mouse_estimates.rds"))
  stopifnot(all(mouse$label[is.finite(mouse$mean)] == "criterion-unmet"))
  full <- run(cohort_labels, roster_path, output, workers = 2L)
  full_counts <- readRDS(file.path(full, "choice_counts.rds"))
  stopifnot(nrow(full_counts$counts) == 54L, sum(is.na(full_counts$manifest$summary_sha256)) == 2L)
  test_choice_versioned_publication(module, path, roster, cohort_labels, roster_path)
  write_persistence(1L)
  updated <- run(pilot_labels, roster_path, output, session_id = id)
  stopifnot(!identical(updated, pilot), !identical(readRDS(file.path(pilot, "choice_counts.rds")),
                                                readRDS(file.path(updated, "choice_counts.rds"))))
  cat("tampering", file = file.path(updated, "inference.csv"), append = TRUE)
  repaired <- run(pilot_labels, roster_path, output, session_id = id)
  stopifnot(!identical(repaired, updated))
  cat("changed", file = roster_path, append = TRUE)
  expect_choice_runner_error(run(pilot_labels, roster_path, output, session_id = id), "roster")
  test_choice_v2_cohort_summary(module, path)
}

# Inputs: choice runner environment, synthetic directory, roster and frozen
# classifier/roster paths. Checks versioned publication and resolved paths.
test_choice_versioned_publication <- function(module, path, roster, classifier, roster_path) {
  rule_env <- new.env()
  source("src/Rcode/tts_session_classification.R", local = rule_env)
  rules <- rule_env$tts_expanded_session_rules()
  version_one <- rules[rules$rule_id == "fitted_iqr_325", ]
  version_two <- transform(version_one, rule_version = "2", spread_limit = 3.5)
  directory <- file.path(path, "two choice rule versions")
  dir.create(directory)
  metadata <- readRDS(file.path(classifier, "metadata.rds"))
  metadata$rules <- rbind(rules, version_two)
  metadata$reference_rule <- rules[1L, ]
  old <- readRDS(file.path(classifier, "labels.rds"))
  labels <- rbind(old, transform(old, rule_id = version_one$rule_id),
                  transform(old, rule_id = version_two$rule_id, rule_version = "2",
                            label = c("criterion-unmet", "unavailable")))
  saveRDS(metadata, file.path(directory, "metadata.rds"))
  saveRDS(labels, file.path(directory, "labels.rds"))
  files <- c("labels.rds", "metadata.rds")
  saveRDS(list(cache_key = metadata$cache_key, output_sha256 = module$tts_cv_sha256(directory, files)),
          file.path(directory, "complete.rds"))
  roster$accuracy_summary <- paste0(sub("_block_performance.csv$", "", roster$input_csv),
                                    "_post_first_correct_accuracy_summary.csv")
  relocated <- file.path(path, "resolved accuracy summary.csv")
  stopifnot(file.copy(roster$accuracy_summary[1L], relocated))
  roster$accuracy_summary[1L] <- relocated
  output <- file.path(path, "versioned choice output")
  completed <- module$run_context_switch_choice_comparison(
    directory, roster_path, output, rule_id = version_two$rule_id, workers = 1L,
    rule_version = "2", resolved_roster = roster[2:1, ])
  saved <- readRDS(file.path(completed, "metadata.rds"))
  inference <- read.csv(file.path(completed, "inference.csv"))
  estimates <- readRDS(file.path(completed, "mouse_estimates.rds"))
  sources <- read.csv(file.path(completed, "choice_sources.csv"))
  stopifnot(saved$rule_id == version_two$rule_id, saved$rule_version == "2",
            identical(as.list(saved$rule), as.list(version_two)), nrow(saved$scope$sessions) == 2L,
            nrow(inference) == 10L, all(inference$family_size == 5L),
            all(inference$rule_version == 2L), all(inference$n_paired == 0L),
            all(estimates$label[is.finite(estimates$mean)] == "criterion-unmet"),
            identical(sources$summary_path[sources$session == roster$session[1L] &
                      sources$outcome == "post_first_correct_accuracy"], relocated),
            !is.null(module$read_choice_completion(completed, "inference.csv")))
}

implementation <- "src/Rcode/run_context_switch_choice_comparison.R"
if (!file.exists(implementation)) stop("Missing choice comparison runner implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
scratch <- tempfile("context_switch_runner_", tmpdir = "data")
dir.create(scratch)
tryCatch(test_choice_comparison_runner(module, normalizePath(scratch)), finally = unlink(scratch, recursive = TRUE))
cat("All choice comparison runner tests passed.\n")
