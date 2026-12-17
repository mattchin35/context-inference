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

# Input: none. Returns integer session ranks in five mice whose paired median
# shifts are 9.5, 9.5, 9.5, -2 and 0, with unequal group counts within mice.
make_session_order_tied_ranks <- function() {
  lower <- list(c(1L, 2L), 1L, 1:4, c(3L, 5L), c(1L, 3L))
  higher <- list(c(5L, 11L, 17L), c(10L, 11L), 12L, 2L, 2L)
  mice <- vector("list", length(lower))
  for (index in seq_along(mice)) {
    order <- c(lower[[index]], higher[[index]])
    mouse <- paste0("CT91", index)
    dates <- as.Date("2026-04-01") + order
    mice[[index]] <- data.frame(mouse = mouse, session = paste(mouse, dates, "120000", sep = "_"),
                               session_order = order, session_date = dates, reason = "",
                               label = rep(c("criterion-unmet", "criterion-met"), lengths(list(lower[[index]], higher[[index]]))))
  }
  do.call(rbind, mice)
}

# Args: one-row cohort comparison and the original per-mouse shifts (positions).
# Returns NULL after checking the t-test, exact ranks and family-one corrections.
check_session_order_paired_inference <- function(cohort, differences) {
  fields <- c("mean_difference", "sd_difference", "ci_lower", "ci_upper", "d_z", "t_statistic", "t_df",
              "wilcoxon_v", "n_ranked", "family_size", "p_t_raw", "p_t_holm", "p_t_bonferroni",
              "p_wilcoxon_raw", "p_wilcoxon_holm", "p_wilcoxon_bonferroni", "t_reason", "wilcoxon_reason")
  stopifnot(all(fields %in% names(cohort)))
  t <- stats::t.test(differences, mu = 0, alternative = "two.sided")
  ranks <- differences[differences != 0]
  w <- stats::wilcox.test(ranks, mu = 0, alternative = "two.sided", exact = TRUE)
  stopifnot(cohort$family_size == 1L, cohort$n_ranked == length(ranks), cohort$t_df == length(differences) - 1L,
            isTRUE(all.equal(cohort$mean_difference, mean(differences))),
            isTRUE(all.equal(cohort$sd_difference, stats::sd(differences))),
            isTRUE(all.equal(cohort$d_z, mean(differences) / stats::sd(differences))),
            isTRUE(all.equal(cohort$t_statistic, unname(t$statistic))),
            isTRUE(all.equal(c(cohort$ci_lower, cohort$ci_upper), as.numeric(t$conf.int))),
            all(c(cohort$p_t_raw, cohort$p_t_holm, cohort$p_t_bonferroni) == t$p.value),
            all(c(cohort$p_wilcoxon_raw, cohort$p_wilcoxon_holm, cohort$p_wilcoxon_bonferroni) == w$p.value),
            cohort$wilcoxon_v == unname(w$statistic), identical(cohort$t_reason, ""), identical(cohort$wilcoxon_reason, ""))
  invisible(NULL)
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
  check_session_order_paired_inference(cohort, c(4, -2.5, 0))
  stopifnot(cohort$mean_difference == 0.5, cohort$median_difference == 0)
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
  stopifnot(ties$mean_difference == 0, ties$n_ranked == 0L, no_pair$n_ranked == 0L,
            all(is.na(c(ties$p_t_holm, ties$p_wilcoxon_holm, no_pair$p_t_holm, no_pair$p_wilcoxon_holm))))

  tied <- module$summarize_session_order(make_session_order_tied_ranks())
  tied_comparison <- module$compare_session_order(tied$mouse_groups)
  shifts <- c(9.5, 9.5, 9.5, -2, 0)
  stopifnot(identical(tied_comparison$mouse_differences$difference, shifts),
            any(tied_comparison$mouse_differences$n_higher != tied_comparison$mouse_differences$n_lower))
  check_session_order_paired_inference(tied_comparison$cohort_comparison, shifts)
  stopifnot(tied_comparison$cohort_comparison$wilcoxon_v == 9, tied_comparison$cohort_comparison$p_wilcoxon_raw == 0.25)

  bad_rank <- sessions
  first_mouse <- which(bad_rank$mouse == "CT900")
  bad_rank$session_order[first_mouse[1L]] <- bad_rank$session_order[first_mouse[2L]]
  expect_session_order_error(module$summarize_session_order(bad_rank), "rank|order|duplicate")
  expect_session_order_error(module$summarize_session_order(rbind(sessions, sessions[1L, ])), "key|duplicate")
  bad_rank$session_order[first_mouse[1L]] <- 1.5
  expect_session_order_error(module$summarize_session_order(bad_rank), "rank|order|integer")
}

# Args: report module, saved v2 tables and writable figure path. Returns NULL.
# Checks that mean-based inference and median-based geometry remain distinct,
# including when rendering a v1 table with a historical sign result alone.
test_session_order_inference_labels <- function(module, tables, scratch) {
  figure <- module$session_order_difference_plot(tables$mouse_differences, tables$cohort_comparison)
  text <- paste(unlist(figure$labels), collapse = " ")
  layers <- ggplot2::ggplot_build(figure)$data
  stopifnot(grepl("paired t", text, ignore.case = TRUE), grepl("mean", text, ignore.case = TRUE),
            grepl("Holm", text, ignore.case = TRUE), grepl("median", text, ignore.case = TRUE),
            layers[[4L]]$x == 0, layers[[3L]]$xmin == -1.25, layers[[3L]]$xmax == 2)

  legacy_fields <- c("n_paired", "n_informative", "n_positive", "n_negative", "n_ties", "median_difference",
                     "q1_difference", "q3_difference", "p_value", "reason")
  legacy <- tables
  legacy$cohort_comparison <- tables$cohort_comparison[legacy_fields]
  old_figure <- module$session_order_difference_plot(legacy$mouse_differences, legacy$cohort_comparison)
  text <- paste(unlist(old_figure$labels), collapse = " ")
  old_summary <- paste(module$session_order_summary_text(legacy, "legacy.R"), collapse = " ")
  stopifnot(grepl("exact sign.test", text, ignore.case = TRUE), grepl("exact sign test", old_summary, ignore.case = TRUE),
            !grepl("paired t|Wilcoxon", paste(text, old_summary), ignore.case = TRUE))
  legacy_dir <- file.path(scratch, "Legacy sign-only report")
  stopifnot(dir.create(legacy_dir))
  path <- file.path(legacy_dir, "session_order_summary.rds")
  saveRDS(legacy, path)
  before <- tools::md5sum(path)
  rendered <- module$render_session_order_report(path, legacy_dir)
  stopifnot(all(file.exists(rendered)), file.exists(file.path(legacy_dir, "session_order_cohort.png")),
            identical(before, tools::md5sum(path)))
  invisible(NULL)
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
  pilot_summary <- paste(readLines(file.path(pilot, "SUMMARY.md")), collapse = " ")
  stopifnot(identical(list.files(pilot, pattern = "[.]png$"), "session_order_CT900.png"),
            !file.exists(file.path(pilot, "cohort_comparison.csv")),
            is.null(pilot_tables$cohort_comparison), !grepl("paired t|Wilcoxon|exact sign test", pilot_summary, ignore.case = TRUE),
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
  saved_comparison <- cohort_tables$cohort_comparison
  numeric_fields <- names(saved_comparison)[vapply(saved_comparison, is.numeric, logical(1))]
  stopifnot(identical(cohort_tables$order_limits, pilot_tables$order_limits),
            nrow(cohort_tables$session_points) == nrow(sessions), comparison$p_value == 1,
            identical(names(comparison), names(saved_comparison)),
            isTRUE(all.equal(saved_comparison[numeric_fields], comparison[numeric_fields], tolerance = 1e-12)),
            file.exists(file.path(cohort, "mouse_differences.csv")),
            all(file.exists(file.path(cohort, c("session_points.csv", "mouse_groups.csv", "metadata.rds", "complete.rds", "SUMMARY.md", "report.log")))),
            length(list.files(cohort, pattern = "[.]png$")) == 5L,
            file.info(file.path(cohort, "session_order_cohort.png"))$size > 1000L)
  marker <- readRDS(file.path(cohort, "complete.rds"))
  metadata <- readRDS(file.path(cohort, "metadata.rds"))
  methods <- metadata$inference_methods
  shared <- "context_switch_paired_inference.R"
  archived <- file.path(cohort, "scripts", "plot_tts_session_order.R")
  summary <- paste(readLines(file.path(cohort, "SUMMARY.md")), collapse = " ")
  stopifnot(identical(marker$output_sha256, module$tts_cv_sha256(cohort, names(marker$output_sha256))),
            identical(metadata, marker$metadata), identical(metadata$version, "2"), identical(metadata$r_version, R.version.string),
            identical(as.integer(metadata$inference_family_size), 1L), metadata$sign_tie_tolerance == 0,
            metadata$signed_rank_zero_tolerance == 0,
            identical(methods$primary$p_holm, "p_t_holm"), identical(methods$primary$p_bonferroni, "p_t_bonferroni"),
            identical(methods$secondary$p_holm, "p_wilcoxon_holm"),
            identical(methods$secondary$p_bonferroni, "p_wilcoxon_bonferroni"),
            identical(methods$historical_sign$p_raw, "p_value"),
            identical(metadata$source_sha256[[shared]], module$tts_cv_sha256(file.path(cohort, "scripts"), shared)[[1L]]),
            grepl("mean", summary, ignore.case = TRUE), grepl("median", summary, ignore.case = TRUE),
            grepl("95%", summary, fixed = TRUE), grepl("paired t", summary, ignore.case = TRUE),
            grepl("Wilcoxon", summary, ignore.case = TRUE), grepl("Holm", summary, ignore.case = TRUE),
            grepl("Bonferroni", summary, ignore.case = TRUE), grepl("p_value", summary, fixed = TRUE),
            grepl("(one|single) (planned )?comparison|family size (of )?one|family size (of )?1", summary, ignore.case = TRUE),
            grepl("raw", summary, ignore.case = TRUE))
  test_session_order_inference_labels(module, cohort_tables, scratch)
  cli <- system2(file.path(R.home("bin"), "Rscript"),
    c("--vanilla", shQuote(script), "--run-dir", shQuote(run), "--mouse", "CT903"), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(cli, "status")), length(cli) == 1L, file.exists(file.path(cli, "session_order_CT903.png")))
  archived_cli <- system2(file.path(R.home("bin"), "Rscript"),
    c("--vanilla", shQuote(archived), "--run-dir", shQuote(run), "--mouse", "CT903"), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(archived_cli, "status")), length(archived_cli) == 1L,
            file.exists(file.path(archived_cli, "session_order_CT903.png")))
  expect_session_order_error(module$plot_tts_session_order(run, mouse = "CT999"), "unknown|mouse")
  saveRDS(data.frame(), file.path(run, "sessions.rds"))
  expect_session_order_error(module$plot_tts_session_order(run), "checksum|changed|hash")
}

# Inputs: order module and writable test directory. Checks that the alternate
# version uses the saved rank and its own label, including in a scoped report.
test_versioned_session_order <- function(module, scratch) {
  sessions <- make_session_order_fixture()
  run <- write_session_order_source(module, file.path(scratch, "versioned order input"), sessions)
  metadata <- readRDS(file.path(run, "metadata.rds"))
  rules <- module$tts_expanded_session_rules()
  alternative <- transform(rules[2L, ], rule_version = "2", spread_limit = 3.5)
  metadata$rules <- rbind(rules, alternative)
  metadata$reference_rule <- rules[1L, ]
  labels <- readRDS(file.path(run, "labels.rds"))
  selected <- labels[labels$rule_id == alternative$rule_id, ]
  id <- sessions$session[1L]
  original <- selected$label[selected$session == id]
  changed <- setdiff(c("criterion-met", "criterion-unmet"), original)
  selected$label[selected$session == id] <- changed
  selected$rule_version <- "2"
  saveRDS(metadata, file.path(run, "metadata.rds"))
  saveRDS(rbind(labels, selected), file.path(run, "labels.rds"))
  files <- c("sessions.rds", "labels.rds", "metadata.rds")
  saveRDS(list(cache_key = metadata$cache_key, output_sha256 = module$tts_cv_sha256(run, files)),
          file.path(run, "complete.rds"))
  output <- file.path(scratch, "versioned order output")
  report <- module$plot_tts_session_order(run, rule_id = alternative$rule_id, rule_version = "2",
                                          session_id = id, output_root = output)
  saved <- readRDS(file.path(report, "metadata.rds"))
  tables <- readRDS(file.path(report, "session_order_summary.rds"))
  point <- tables$session_points
  stopifnot(dirname(report) == output, saved$scope$type == "session", saved$rule_version == "2",
            identical(as.list(saved$rule), as.list(alternative)), nrow(point) == 1L,
            point$session == id, point$label == changed, point$session_order == sessions$session_order[1L],
            tables$cohort_comparison$family_size == 1L, tables$cohort_comparison$n_paired == 0L)
}

script <- "src/Rcode/plot_tts_session_order.R"
if (!file.exists(script)) stop("Missing recorded session-order implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(script, local = module)
scratch <- tempfile("session_order_report_", tmpdir = "data")
dir.create(scratch)
tryCatch({
  test_session_order_summaries(module, make_session_order_fixture())
  test_versioned_session_order(module, normalizePath(scratch))
  test_saved_session_order_report(module, normalizePath(scratch), normalizePath(script))
}, finally = unlink(scratch, recursive = TRUE))
cat("All session-order summary and figure tests passed.\n")
