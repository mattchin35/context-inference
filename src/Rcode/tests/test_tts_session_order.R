# Check the descriptive session-order figures and the single paired cohort test.

# Input: none. Returns shuffled session rows with positive, negative, tied and
# unpaired mice, unequal group sizes, and one unclassifiable recorded session.
make_session_order_fixture <- function() {
  sessions <- data.frame(
    mouse = rep(paste0("CT90", 0:3), c(5L, 4L, 4L, 1L)),
    session_order = c(1L, 3L, 5L, 7L, 19L, 1L, 2L, 3L, 5L, 1L, 2L, 3L, 4L, 8L),
    label = c("criterion-unmet", "criterion-unmet", "criterion-met", "criterion-met", "unavailable",
      "criterion-met", "criterion-met", "criterion-unmet", "criterion-unmet",
      "criterion-met", "criterion-unmet", "criterion-unmet", "criterion-met", "criterion-met"))
  sessions$session_date <- as.Date("2026-04-01") + sessions$session_order
  sessions$session <- paste(sessions$mouse, sessions$session_date, "120000", sep = "_")
  sessions$reason <- ifelse(sessions$label == "unavailable", "No eligible blocks", "")
  sessions[rev(seq_len(nrow(sessions))), ]
}

# Args: expression and case-insensitive message pattern. Returns NULL after
# checking that the expression failed for the expected reason.
expect_session_order_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Args: report module and synthetic session rows. Verifies support, positions,
# quartiles and mouse-level inference against independent hand calculations.
test_session_order_summaries <- function(module, sessions) {
  summary <- module$summarize_session_order(sessions)
  stopifnot(identical(summary, module$summarize_session_order(sessions[rev(seq_len(nrow(sessions))), ])))
  points <- summary$session_points
  groups <- summary$mouse_groups
  stopifnot(nrow(points) == nrow(sessions), !anyDuplicated(points[c("mouse", "session")]),
            identical(points$session_order[points$mouse == "CT900"], c(1L, 3L, 5L, 7L, 19L)),
            subset(points, label == "unavailable")$reason == "No eligible blocks",
            is.na(subset(points, label == "unavailable")$cohort_x),
            length(unique(subset(points, session_order == 1L & label == "criterion-met")$cohort_x)) == 2L)
  a <- subset(groups, mouse == "CT900")
  stopifnot(identical(a$n_sessions, c(2L, 2L, 1L)), identical(a$median_order, c(2, 6, NA_real_)),
            identical(a$q1_order, c(1.5, 5.5, NA_real_)), identical(a$q3_order, c(2.5, 6.5, NA_real_)))
  b_low <- subset(groups, mouse == "CT901" & label == "criterion-unmet")
  stopifnot(b_low$n_sessions == 2L, b_low$median_order == 4, b_low$q1_order == 3.5, b_low$q3_order == 4.5)
  d <- subset(groups, mouse == "CT903")
  stopifnot(identical(d$n_sessions, c(0L, 1L, 0L)), identical(d$median_order, c(NA_real_, 8, NA_real_)),
            identical(d$q1_order, d$median_order), identical(d$q3_order, d$median_order))
  extra <- subset(sessions, mouse == "CT900" & session_order == 7L)
  extra$session <- "CT900_2026-04-10_120000"
  extra$session_date <- as.Date("2026-04-10")
  extra$session_order <- 9L
  example <- module$summarize_session_order(rbind(sessions, extra))
  odd <- subset(example$mouse_groups, mouse == "CT900" & label == "criterion-met")
  stopifnot(odd$n_sessions == 3L, odd$median_order == 7, odd$q1_order == 6, odd$q3_order == 8)

  comparison <- module$compare_session_order(groups)
  mice <- comparison$mouse_differences
  cohort <- comparison$cohort_comparison
  stopifnot(identical(mice$difference, c(4, -2.5, 0, NA_real_)),
            identical(mice$paired, c(TRUE, TRUE, TRUE, FALSE)),
            cohort$n_paired == 3L, cohort$n_positive == 1L, cohort$n_negative == 1L,
            cohort$n_ties == 1L, cohort$n_informative == 2L, cohort$median_difference == 0,
            cohort$q1_difference == -1.25, cohort$q3_difference == 2, cohort$p_value == 1)
  pooled <- median(sessions$session_order[sessions$label == "criterion-met"]) -
            median(sessions$session_order[sessions$label == "criterion-unmet"])
  stopifnot(pooled == 1, cohort$median_difference != pooled)

  mixed <- groups[rep(which(groups$mouse == "CT900"), 5L), ]
  mixed$mouse <- rep(paste0("CT91", 0:4), each = 3L)
  mixed$median_order[mixed$label == "criterion-met"] <- c(6, 5, 4, 1, 2)
  test <- module$compare_session_order(mixed)$cohort_comparison
  stopifnot(test$n_paired == 5L, test$n_ties == 1L, test$n_informative == 4L,
            isTRUE(all.equal(test$p_value, .625, tolerance = 1e-14)))
  ties <- module$compare_session_order(subset(groups, mouse == "CT902"))$cohort_comparison
  no_pair <- module$compare_session_order(subset(groups, mouse == "CT903"))$cohort_comparison
  stopifnot(ties$n_paired == 1L, ties$median_difference == 0, is.na(ties$p_value), ties$reason == "all_ties",
            no_pair$n_paired == 0L, is.na(no_pair$median_difference), is.na(no_pair$p_value),
            no_pair$reason == "no_paired_mice")

  bad_rank <- sessions
  first_mouse <- which(bad_rank$mouse == "CT900")
  bad_rank$session_order[first_mouse[1L]] <- bad_rank$session_order[first_mouse[2L]]
  expect_session_order_error(module$summarize_session_order(bad_rank), "rank|order|duplicate")
  expect_session_order_error(module$summarize_session_order(rbind(sessions, sessions[1L, ])), "key|duplicate")
  bad_rank$session_order[first_mouse[1L]] <- 1.5
  expect_session_order_error(module$summarize_session_order(bad_rank), "rank|order|integer")
}

# Args: report module, output directory path and synthetic sessions. Creates
# saved expanded classification inputs with a completion marker and returns
# the normalized run directory. All observations are synthetic.
write_session_order_source <- function(module, directory, sessions) {
  dir.create(directory)
  sessions$agreement <- ifelse(sessions$label == "unavailable", "unavailable",
    ifelse(sessions$label == "criterion-met", "all_met", "all_unmet"))
  for (field in names(module$classification_feature_names())) sessions[[field]] <- 1
  rules <- module$tts_expanded_session_rules()
  labels <- merge(sessions[c("mouse", "session", "label", "reason")], rules[c("rule_id", "rule_version")], by = NULL)
  labels$slope_pass <- labels$intercept_pass <- labels$spread_pass <- labels$label == "criterion-met"
  labels$failure_combination <- ifelse(labels$label == "criterion-unmet", "slope+intercept+spread", NA_character_)
  key <- list(analysis_version = "synthetic_session_order")
  saveRDS(sessions, file.path(directory, "sessions.rds"))
  saveRDS(labels, file.path(directory, "labels.rds"))
  saveRDS(list(cache_key = key, rule_id = "fitted_primary", rule_version = "1",
    scope = list(type = "cohort", sessions = sessions[c("mouse", "session")])), file.path(directory, "metadata.rds"))
  files <- c("sessions.rds", "labels.rds", "metadata.rds")
  saveRDS(list(cache_key = key, output_sha256 = module$tts_cv_sha256(directory, files)), file.path(directory, "complete.rds"))
  normalizePath(directory, mustWork = TRUE)
}

# Args: report module and writable path. Exercise CLI, figures and exact table
# round trips using saved inputs. Returns NULL after the artifact checks.
test_saved_session_order_report <- function(module, scratch, script) {
  sessions <- make_session_order_fixture()
  run <- write_session_order_source(module, file.path(scratch, "Synthetic expanded run"), sessions)
  pilot <- module$plot_tts_session_order(run, mouse = "CT900")
  pilot_tables <- readRDS(file.path(pilot, "session_order_summary.rds"))
  stopifnot(identical(list.files(pilot, pattern = "[.]png$"), "session_order_CT900.png"),
            !file.exists(file.path(pilot, "cohort_comparison.csv")),
            identical(pilot_tables$session_points$session_order, c(1L, 3L, 5L, 7L, 19L)),
            identical(pilot_tables$session_points$session_date, as.Date("2026-04-01") + c(1L, 3L, 5L, 7L, 19L)))
  figure <- module$session_order_mouse_plot(pilot_tables$session_points, pilot_tables$mouse_groups,
                                           pilot_tables$order_limits)
  layers <- ggplot2::ggplot_build(figure)$data
  stopifnot(isTRUE(all.equal(sort(layers[[1L]]$y), c(1, 3, 5, 7))),
            identical(layers[[2L]]$ymin, c(1.5, 5.5)), identical(layers[[2L]]$ymax, c(2.5, 6.5)),
            identical(layers[[3L]]$y, c(2, 6)))

  cohort <- module$plot_tts_session_order(run)
  cohort_tables <- readRDS(file.path(cohort, "session_order_summary.rds"))
  comparison <- utils::read.csv(file.path(cohort, "cohort_comparison.csv"))
  stopifnot(identical(cohort_tables$order_limits, pilot_tables$order_limits),
            nrow(cohort_tables$session_points) == nrow(sessions), comparison$p_value == 1,
            file.exists(file.path(cohort, "mouse_differences.csv")),
            all(file.exists(file.path(cohort, c("session_points.csv", "mouse_groups.csv", "metadata.rds", "complete.rds", "SUMMARY.md", "report.log")))),
            length(list.files(cohort, pattern = "[.]png$")) == 5L,
            file.info(file.path(cohort, "session_order_cohort.png"))$size > 1000L)
  marker <- readRDS(file.path(cohort, "complete.rds"))
  stopifnot(identical(marker$output_sha256, module$tts_cv_sha256(cohort, names(marker$output_sha256))))
  cli <- system2(file.path(R.home("bin"), "Rscript"),
    c("--vanilla", shQuote(script), "--run-dir", shQuote(run), "--mouse", "CT903"), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(cli, "status")), length(cli) == 1L, file.exists(file.path(cli, "session_order_CT903.png")))
  expect_session_order_error(module$plot_tts_session_order(run, mouse = "CT999"), "unknown|mouse")
  saveRDS(data.frame(), file.path(run, "sessions.rds"))
  expect_session_order_error(module$plot_tts_session_order(run), "checksum|changed|hash")
}

script <- "src/Rcode/plot_tts_session_order.R"
if (!file.exists(script)) stop("Missing recorded session-order implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(script, local = module)
scratch <- tempfile("session_order_report_", tmpdir = "data")
dir.create(scratch)
tryCatch({
  test_session_order_summaries(module, make_session_order_fixture())
  test_saved_session_order_report(module, normalizePath(scratch), normalizePath(script))
}, finally = unlink(scratch, recursive = TRUE))
cat("All session-order summary and figure tests passed.\n")
