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
  inference <- utils::read.csv(file.path(pilot, "inference.csv"))
  stopifnot(nrow(inference) == 10L, all(inference$n_paired == 0L), all(is.na(inference$p_holm)))

  swapped <- run(swapped_labels, roster_path, output, session_id = id)
  stopifnot(identical(readRDS(file.path(pilot, "choice_counts.rds")), readRDS(file.path(swapped, "choice_counts.rds"))))
  mouse <- readRDS(file.path(swapped, "mouse_estimates.rds"))
  stopifnot(all(mouse$label[is.finite(mouse$mean)] == "criterion-unmet"))
  full <- run(cohort_labels, roster_path, output, workers = 2L)
  full_counts <- readRDS(file.path(full, "choice_counts.rds"))
  stopifnot(nrow(full_counts$counts) == 54L, sum(is.na(full_counts$manifest$summary_sha256)) == 2L)
  write_persistence(1L)
  updated <- run(pilot_labels, roster_path, output, session_id = id)
  stopifnot(!identical(updated, pilot), !identical(readRDS(file.path(pilot, "choice_counts.rds")),
                                                readRDS(file.path(updated, "choice_counts.rds"))))
  cat("tampering", file = file.path(updated, "inference.csv"), append = TRUE)
  repaired <- run(pilot_labels, roster_path, output, session_id = id)
  stopifnot(!identical(repaired, updated))
  cat("changed", file = roster_path, append = TRUE)
  expect_choice_runner_error(run(pilot_labels, roster_path, output, session_id = id), "roster")
}

implementation <- "src/Rcode/run_context_switch_choice_comparison.R"
if (!file.exists(implementation)) stop("Missing choice comparison runner implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
scratch <- tempfile("context_switch_runner_", tmpdir = "data")
dir.create(scratch)
tryCatch(test_choice_comparison_runner(module, normalizePath(scratch)), finally = unlink(scratch, recursive = TRUE))
cat("All choice comparison runner tests passed.\n")
