# Check saved-table summaries and recorded-order figures on a synthetic cohort.

# Input: none. Returns shuffled session evidence and seven rule labels per
# session. True order is numeric within mouse; fit metrics use choices or
# choices per prior reward and the slow-switch measure is a percentage.
make_classification_report_fixture <- function() {
  ids <- c("CT900_2026-05-01_100000", "CT900_2026-05-01_120000", "CT900_2026-05-04_090000",
           "CT900_2026-05-05_090000", "CT901_2026-05-06_110000")
  sessions <- data.frame(mouse = c(rep("CT900", 4), "CT901"), session = ids,
    session_order = c(1L:4L, 1L), session_date = as.Date(substr(ids, 7L, 16L)),
    B = c(.10, NA, .60, .30, .10), A = c(2, NA, 1, 3, 5), residual_iqr = c(1, NA, 2, 2, 3.25),
    residual_sd = c(2, NA, 3, 2, 5), residual_mad_raw = c(1, NA, 1.5, 1, 2),
    median_tts = c(2, NA, 2, 3, 3), p90_tts = c(3, NA, 5, 5, 7),
    observed_iqr = c(2, NA, 3, 2, 3), observed_mad_raw = c(1, NA, 1, 1, 2),
    n_eligible = c(10L, 0L, 10L, 10L, 10L), n_tts_gt5 = c(0L, 0L, 1L, 1L, 2L),
    pct_tts_gt5 = c(0, NA, 10, 10, 20), n_invalid_tts = c(0L, 2L, 0L, 0L, 1L),
    n_original = c(10L, 2L, 10L, 10L, 11L), n_excluded = c(0L, 2L, 0L, 0L, 1L),
    right_n_blocks = c(5L, NA, 4L, 7L, 5L), right_n_distinct_nrew = c(3L, NA, 2L, 5L, 2L),
    right_intercept_extrapolated = c(FALSE, NA, FALSE, TRUE, TRUE),
    label = c("criterion-met", "unavailable", "criterion-unmet", "criterion-met", "criterion-unmet"),
    agreement = c("all_met", "unavailable", "all_unmet", "all_met", "all_unmet"))
  rules <- c("fitted_primary", "fitted_iqr_325", "slow_15", "slow_18", "fitted_modified",
             "observed_iqr_3", "observed_iqr_325")
  labels <- do.call(rbind, lapply(rules, function(rule) {
    data <- transform(sessions[c("mouse", "session", "label")], rule_id = rule, rule_version = "1",
      slope_pass = c(TRUE, NA, FALSE, TRUE, TRUE), intercept_pass = c(TRUE, NA, TRUE, TRUE, FALSE),
      iqr_pass = c(TRUE, NA, TRUE, TRUE, FALSE), spread_pass = c(TRUE, NA, TRUE, TRUE, FALSE),
      failure_combination = c(NA, NA, "slope", NA, "intercept+spread"), reason = c("", "no_eligible", "", "", ""))
    if (rule == "observed_iqr_3") {
      data$label[5L] <- "criterion-met"
      data$intercept_pass[5L] <- data$iqr_pass[5L] <- data$spread_pass[5L] <- TRUE
      data$failure_combination[5L] <- NA_character_
    }
    data
  }))
  list(sessions = sessions[c(3, 5, 1, 4, 2), ], labels = labels, rules = rules)
}

# Args: writable directory, fixture, repository runner environment. Save
# canonical RDS inputs and their completion hashes; return NULL.
write_classification_report_fixture <- function(directory, fixture, runner) {
  dir.create(directory)
  saveRDS(fixture$sessions, file.path(directory, "sessions.rds"))
  saveRDS(fixture$labels, file.path(directory, "labels.rds"))
  key <- list(analysis_version = "synthetic_expanded_report")
  saveRDS(list(cache_key = key, rule_id = "fitted_primary", rule_version = "1",
    scope = list(type = "cohort", sessions = fixture$sessions[c("mouse", "session")])),
    file.path(directory, "metadata.rds"))
  paths <- c("sessions.rds", "labels.rds", "metadata.rds")
  saveRDS(list(cache_key = key, output_sha256 = runner$tts_cv_sha256(directory, paths)),
    file.path(directory, "complete.rds"))
}

# Args: expression and case-insensitive message pattern. Fails unless the error
# matches. Returns NULL invisibly after checking the error.
expect_classification_report_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Args: completed synthetic report path. Checks keyed numerical summaries and
# plot source rows (including unavailable values) and returns invisibly.
check_classification_report <- function(report) {
  table_from <- function(name) utils::read.csv(file.path(report, paste0(name, ".csv")), na.strings = c("", "NA"))
  estimates <- table_from("paired_feature_differences")
  slope <- subset(estimates, feature == "B" & mouse == "CT900")
  stopifnot(slope$n_met == 2L, slope$n_unmet == 1L, isTRUE(all.equal(slope$mean_met, .20)),
            isTRUE(all.equal(slope$difference, -.40)),
            is.na(subset(estimates, feature == "B" & mouse == "CT901")$difference))
  aggregate <- subset(table_from("cohort_feature_differences"), feature == "B")
  stopifnot(aggregate$n_paired_mice == 1L, isTRUE(all.equal(aggregate$mean_difference, -.40)))

  timeline <- subset(table_from("exposure_source"), mouse == "CT900" & feature == "B")
  stopifnot(identical(timeline$session_order, 1:4), is.na(timeline$value[2L]),
            timeline$label[2L] == "unavailable", timeline$days_since_previous_recorded[3L] == 3L,
            timeline$segment[1L] != timeline$segment[3L], timeline$segment[3L] == timeline$segment[4L])
  limits <- table_from("exposure_cutoffs")
  stopifnot(identical(sort(subset(limits, feature == "B")$cutoff), c(-.5, .5)),
            subset(limits, feature == "A")$cutoff == 4, subset(limits, feature == "residual_iqr")$cutoff == 3)
  met <- subset(table_from("exposure_groups"), mouse == "CT900" & label == "criterion-met")
  stopifnot(met$n_sessions == 2L, met$median_session_order == 2.5)

  failures <- subset(table_from("failure_counts"), scope == "cohort")
  stopifnot(nrow(failures) == 7L, sum(failures$n_sessions) == 2L,
            subset(failures, failure_combination == "slope")$n_sessions == 1L,
            subset(failures, failure_combination == "intercept+spread")$n_sessions == 1L)
  agreement <- subset(table_from("agreement_counts"), scope == "cohort")
  stopifnot(subset(agreement, agreement == "unavailable")$n_sessions == 1L,
            subset(agreement, agreement == "all_unmet")$n_sessions == 2L)
  transitions <- subset(table_from("rule_transitions"), scope == "cohort" & rule_id == "observed_iqr_3")
  stopifnot(sum(transitions$n_sessions) == 5L,
            subset(transitions, primary_label == "criterion-unmet" & alternate_label == "criterion-met")$n_sessions == 1L)
  disagreements <- subset(table_from("rule_disagreements"), rule_id == "observed_iqr_3" & mouse == "CT901")
  stopifnot(nrow(disagreements) == 1L, disagreements$A == 5, disagreements$median_tts == 3,
            disagreements$residual_iqr == 3.25, disagreements$observed_iqr == 3)
  support <- table_from("support_summary")
  stopifnot(subset(support, scope == "cohort" & label == "unavailable")$n_invalid_tts == 2L)
  met_support <- subset(support, scope == "mouse" & mouse == "CT900" & label == "criterion-met")
  stopifnot(met_support$n_eligible == 20L, met_support$right_n_blocks == 12L,
            met_support$median_right_n_distinct_nrew == 4, met_support$n_right_intercept_extrapolated == 1L)
  relationships <- table_from("relationships_source")
  median_pair <- subset(relationships, x == "A" & y == "median_tts" & mouse == "CT901")
  stopifnot(nrow(median_pair) == 1L, median_pair$matched, median_pair$x_value == 5, median_pair$y_value == 3)
  expected_plots <- c("training_history_CT900.png", "training_history_CT901.png", "session_features.png",
    "fitted_relationships.png", "fitted_observed.png", "failure_combinations.png")
  stopifnot(all(file.info(file.path(report, expected_plots))$size > 1000L),
            all(file.exists(file.path(report, c("SUMMARY.md", "report.log", "metadata.rds", "complete.rds")))))
}

script <- "src/Rcode/plot_tts_session_classification.R"
if (!file.exists(script)) stop("Missing expanded classification report implementation.", call. = FALSE)
reporter <- new.env(parent = globalenv())
source(script, local = reporter)
runner <- new.env(parent = globalenv())
source("src/Rcode/run_tts_session_classification.R", local = runner)
scratch <- tempfile("tts_training_report_", tmpdir = "data")
dir.create(scratch)
tryCatch({
  run <- file.path(normalizePath(scratch), "Synthetic expanded run")
  write_classification_report_fixture(run, make_classification_report_fixture(), runner)
  report <- reporter$plot_tts_session_classification(run)
  check_classification_report(report)
  session_path <- file.path(run, "sessions.rds")
  saveRDS(data.frame(), session_path)
  expect_classification_report_error(reporter$plot_tts_session_classification(run), "hash|changed|checksum")
}, finally = unlink(scratch, recursive = TRUE))
cat("All saved classification report tests passed.\n")
