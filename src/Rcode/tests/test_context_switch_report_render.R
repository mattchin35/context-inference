# Exercise report assembly with compact saved-shaped inputs under ignored .cache.

# Inputs: a destination path and data.frame. Writes a saved-table CSV fixture.
report_fixture_write_csv <- function(path, data) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(data, path, row.names = FALSE, na = "")
}

# Create the fixed source-tree layout used by the report renderer. The returned
# paths let a later integration check inspect the exact synthetic inputs.
create_context_switch_report_fixture <- function(root = ".cache/context_switch_report_fixture") {
  data_root <- file.path(root, "data")
  cross <- file.path(data_root, "cross_mouse_analysis")
  cv <- file.path(cross, "tts_cv/tts_cv_2026-12-09_095511/figures/report_2026-12-09_103738")
  criterion <- file.path(cross, "tts_criterion/tts_criterion_2026-12-09_133326")
  criterion_plot <- file.path(cross, "tts_criterion/tts_criterion_2026-12-09_131519/figures/criterion_report_2026-12-09_131543")
  classification <- file.path(cross, "tts_session_classification/tts_session_classification_2026-12-14_201957/figures/tts_session_classification_2026-12-14_201958")
  order <- file.path(cross, "tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538")
  choice <- file.path(cross, "context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539")
  engagement <- file.path(cross, "context_switch_engagement/context_switch_engagement_2026-12-16_184058")
  heldout_run <- file.path(cross, "context_switch_heldout/context_switch_heldout_2026-12-16_081947")
  heldout <- file.path(heldout_run, "figures/heldout_figures_2026-12-16_082016")
  robustness <- file.path(cross, "context_switch_heldout/context_switch_robustness_2026-12-16_083901")

  # Inputs: directory, filename, and one-byte marker. Writes a valid small PNG
  # with its marker visible, and unique bytes for copy checks.
  source_png <- function(directory, filename, marker) {
    dir.create(directory, recursive = TRUE, showWarnings = FALSE)
    grDevices::png(file.path(directory, filename), width = 40, height = 30, bg = "white")
    graphics::par(mar = rep(0, 4))
    graphics::plot.new()
    graphics::text(.5, .5, labels = marker)
    grDevices::dev.off()
  }
  for (i in seq_along(c("rmse_weightings.png", "session_rmse_by_model.png"))) {
    source_png(cv, c("rmse_weightings.png", "session_rmse_by_model.png")[i], i)
  }
  model_scores <- data.frame(model_id = paste0("M", 1:7), rmse_equal_session = c(4.8, 4.6, 4.207, 4.7, 4.773, 4.9, 5),
    rmse_pooled_blocks = c(4.8, 4.6, 4.2, 4.7, 4.77, 4.9, 5), rmse_equal_mouse = c(4.8, 4.6, 4.2, 4.7, 4.77, 4.9, 5),
    status = "complete", n_expected = 100L, n_scored = 100L)
  report_fixture_write_csv(file.path(dirname(dirname(cv)), "model_scores.csv"), model_scores)
  source_png(file.path(choice, "figures"), "choice_comparison_cohort.png", 3)
  source_png(file.path(choice, "figures"), "paired_mouse_differences.png", 4)
  for (i in seq_along(c("engagement_cohort_overview.png", "engagement_mouse_differences.png",
                       "engagement_session_latency_cloud.png", "engagement_session_latency_cloud_after_omission.png",
                       "engagement_session_latency_cloud_after_reward.png"))) {
    source_png(engagement, c("engagement_cohort_overview.png", "engagement_mouse_differences.png",
      "engagement_session_latency_cloud.png", "engagement_session_latency_cloud_after_omission.png",
      "engagement_session_latency_cloud_after_reward.png")[i], i + 4L)
  }
  source_png(heldout, "effect_estimates.png", 10)
  source_png(heldout, "behavioral_curves.png", 11)

  trials <- data.frame(cur_trial = 8:14, cur_block = c(2L, rep(3L, 6L)), state_int = c(0L, rep(1L, 6L)),
    action = c(0L, 0L, 0L, 0L, 1L, 0L, 1L), correct = c(1L, 0L, 0L, 0L, 1L, 0L, 1L),
    reward = c(1L, 0L, 0L, 0L, 0L, 0L, 1L))
  report_fixture_write_csv(file.path(data_root, "CT024/CT024_20260609_latent_inference/processed/CT024_2026-06-09_143852_trials.csv"), trials)

  plot_rows <- data.frame(mouse = "CT024", session = "CT024_2026-06-09_143852", model_formula = "rewards_plus_side",
    lambda_choice = "lambda.min", row_type = c(rep("block", 4), rep("fit_line", 4)),
    side = c("left", "left", "right", "right", "left", "left", "right", "right"),
    block_ix = c(3L, 4L, 5L, 6L, NA, NA, NA, NA), nrew = c(1, 2, 0, 3, 0, 1, 0, 1),
    tts = c(3, 2, 4, 2, NA, NA, NA, NA), predicted_tts = c(NA, NA, NA, NA, 1.62, 1.62, 1.62, 1.62))
  report_fixture_write_csv(file.path(criterion_plot, "session_plot_data.csv"), plot_rows)
  slopes <- expand.grid(mouse = "CT024", session = c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121"),
    model_formula = c("rewards_plus_side", "rewards_x_side"), lambda_choice = c("lambda.min", "lambda.1se"),
    stringsAsFactors = FALSE)
  slopes$status <- "ok"
  slopes$average_reward_slope <- rep(c(0, .187, .1, .2), length.out = nrow(slopes))
  slopes$slope_pass <- abs(slopes$average_reward_slope) < .5
  report_fixture_write_csv(file.path(criterion, "features.csv"), slopes)
  criterion_summary <- data.frame(comparison_scope = c("across_formulas", "across_formulas", "across_penalties", "across_penalties"),
    feature = "B", lambda_choice = c("lambda.min", "lambda.1se", "both", "both"),
    model_formula = c(NA, NA, "rewards_plus_side", "rewards_x_side"), n_sessions = 2L, n_available = 2L,
    n_unavailable = 0L, n_changed = 1L, n_unchanged = 1L)
  criterion_report <- file.path(criterion, "figures/criterion_report_2026-12-09_133459")
  report_fixture_write_csv(file.path(criterion_report, "slope_condition_summary.csv"), criterion_summary)
  report_fixture_write_csv(file.path(criterion_report, "slope_condition_crossings.csv"),
    data.frame(comparison_scope = "across_penalties", mouse = "CT024", session = "CT024_2026-06-01_155121",
      feature = "B", lambda_choice = "both", first_condition = "lambda.min", second_condition = "lambda.1se",
      first_pass = TRUE, second_pass = FALSE))

  features <- expand.grid(mouse = "CT024", session = c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121"),
    feature = c("B", "A", "residual_iqr"), stringsAsFactors = FALSE)
  features$label <- ifelse(grepl("06-09", features$session), "criterion-met", "criterion-unmet")
  features$value <- ifelse(features$session == "CT024_2026-06-09_143852",
    c(B = 0, A = 1.62, residual_iqr = 1)[features$feature],
    c(B = .187, A = 3.41, residual_iqr = 3.53)[features$feature])
  report_fixture_write_csv(file.path(classification, "exposure_source.csv"), features)
  report_fixture_write_csv(file.path(classification, "exposure_cutoffs.csv"),
    data.frame(feature = c("B", "A", "residual_iqr"), cutoff = c(.5, 4, 3)))
  mouse_groups <- expand.grid(mouse = sprintf("CT%03d", 1:9), label = c("criterion-met", "criterion-unmet"),
    stringsAsFactors = FALSE)
  mouse_groups$n_sessions <- ifelse(mouse_groups$label == "criterion-met", 2L, 1L)
  report_fixture_write_csv(file.path(order, "mouse_groups.csv"), mouse_groups)
  order_mice <- data.frame(mouse = sprintf("CT%03d", 1:9), n_paired = 9L, mean_difference = 9.17,
    median_difference = 9.5, q1_difference = 7.5, q3_difference = 9.5, ci_lower = 7.5,
    ci_upper = 10.83, p_t_holm = .01)
  report_fixture_write_csv(file.path(order, "mouse_differences.csv"), transform(order_mice,
    paired = TRUE, difference = seq_len(9), n_met = 1L, n_unmet = 1L))
  report_fixture_write_csv(file.path(order, "cohort_comparison.csv"), order_mice[1L, ])
  report_fixture_write_csv(file.path(order, "session_points.csv"), data.frame(mouse = "CT001", session = c("s1", "s2"),
    session_order = 1:2, label = c("criterion-met", "criterion-unmet")))

  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  choice_diff <- expand.grid(mouse = sprintf("CT%03d", 1:9), outcome = outcomes,
    contrast = c(paste0("choice_", 1:4), "average"), stringsAsFactors = FALSE)
  choice_diff$difference_pp <- seq_len(nrow(choice_diff)) / 10
  report_fixture_write_csv(file.path(choice, "mouse_differences.csv"), choice_diff)
  report_fixture_write_csv(file.path(choice, "labels.csv"), data.frame(mouse = "CT024",
    session = c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121"),
    n_eligible = c(4L, 3L), B = c(0, .187), A = c(1.62, 3.41), residual_iqr = c(1, 3.53),
    slope_pass = TRUE, intercept_pass = TRUE, iqr_pass = c(TRUE, FALSE),
    label = c("criterion-met", "criterion-unmet"), rule_id = "fitted_primary", rule_version = "1"))
  inference <- expand.grid(outcome = outcomes, contrast = c(paste0("choice_", 1:4), "average"),
    stringsAsFactors = FALSE)
  inference$n_paired <- 9L
  inference$mean_pp <- seq_len(nrow(inference)) / 10
  inference$ci_lower_pp <- inference$mean_pp - 1
  inference$ci_upper_pp <- inference$mean_pp + 1
  inference$d_z <- inference$mean_pp / 10
  inference$p_t_holm <- seq_len(nrow(inference)) / 100
  inference$p_wilcoxon_holm <- seq_len(nrow(inference)) / 90
  report_fixture_write_csv(file.path(choice, "inference.csv"), inference)

  # Saved latency values remain seconds; the test checks millisecond display only.
  latency_inference <- data.frame(endpoint = c("overall_median", "overall_iqr", "first_correct", "after_reward",
    "after_omission", "after_incorrect", "post_omission_minus_reward"), n_paired = 9L,
    mean_difference_s = c(.05, .12, .08, .007, .19, .16, .183),
    ci_lower_s = c(-.063, -.05, -.06, -.01, .1, -.04, .1),
    ci_upper_s = c(.162, .29, .22, .024, .28, .36, .266),
    family = c("primary", rep("secondary", 6)), d_z = c(.4, .3, .6, .2, 1.2, .5, 1.3),
    p_t_raw = c(.1, .6, .3, .9, .005, .2, .002),
    p_wilcoxon_raw = c(.095, .65, .35, .94, .007, .22, .003))
  for (method in c("t", "wilcoxon")) {
    raw <- latency_inference[[paste0("p_", method, "_raw")]]
    latency_inference[[paste0("p_", method, "_holm")]] <- c(raw[1L], stats::p.adjust(raw[-1L], "holm"))
  }
  report_fixture_write_csv(file.path(engagement, "inference.csv"), latency_inference)
  latency_mice <- merge(data.frame(mouse = sprintf("CT%03d", 1:9), mean_unmet_s = (1:9) / 20),
                        latency_inference[c("endpoint", "mean_difference_s")])
  report_fixture_write_csv(file.path(engagement, "mouse_differences.csv"), transform(latency_mice,
    mean_met_s = mean_unmet_s + mean_difference_s, difference_s = mean_difference_s, n_met = 2L, n_unmet = 1L))
  endpoint_measures <- data.frame(endpoint = c(latency_inference$endpoint, "post_omission_minus_reward"),
    measure = c("all_choices", "all_choices", "first_correct", "after_reward", "after_omission",
      "after_incorrect", "n_post_omission", "n_post_reward"))
  latency_support <- merge(endpoint_measures,
    data.frame(label = c("criterion-met", "criterion-unmet"), n_sessions = c(18L, 9L)))
  report_fixture_write_csv(file.path(engagement, "support.csv"), transform(latency_support,
    scope = "paired", n_mice = 9L, total_count = n_sessions * 100L, median_count = 100L,
    min_count = 10L, max_count = 150L))
  report_fixture_write_csv(file.path(engagement, "session_counts.csv"), data.frame(mouse = "CT001", session = "s1",
    n_attempts = 50L, n_uncoded = 1L, n_no_choice = 2L, n_incomplete = 0L, n_manual_reward = 0L,
    manual_reward_denominator = 48L, manual_reward_fraction = 0, n_post_omission = 10L, n_post_reward = 12L, label = "criterion-met"))

  reference <- data.frame(outcome = outcomes, contrast = "average", mean_pp = c(-14, 5),
    ci_lower_pp = c(-18, 1), ci_upper_pp = c(-10, 9), n_paired = 9L)
  report_fixture_write_csv(file.path(heldout_run, "reference_inference.csv"), reference)
  split <- expand.grid(outcome = outcomes, design = c("five_fold", "ten_fold", "chronological"),
    portion = c("shared", "heldout"), stringsAsFactors = FALSE)
  split$contrast <- "average"
  split$mean_pp <- seq_len(nrow(split))
  split$ci_lower_pp <- split$mean_pp - 1
  split$ci_upper_pp <- split$mean_pp + 1
  report_fixture_write_csv(file.path(heldout_run, "split_inference.csv"), split)

  omission_keys <- expand.grid(comparison = c("whole_session", "five_fold_heldout"), outcome = outcomes,
    stringsAsFactors = FALSE)
  influence <- omission_keys[rep(seq_len(nrow(omission_keys)), each = 9L), ]
  influence$contrast <- "average"
  influence$omitted_mouse <- rep(sprintf("CT%03d", 1:9), times = nrow(omission_keys))
  influence$full_mean <- 0
  influence$omitted_mean <- seq_len(nrow(influence)) / 10
  influence$n_paired <- 9L
  report_fixture_write_csv(file.path(robustness, "influence_omissions.csv"), influence)
  omissions <- transform(omission_keys, contrast = "average", omitted_mean_pp = 0.4, n_paired_omitted = 9L)
  report_fixture_write_csv(file.path(robustness, "omissions.csv"), omissions)
  support <- expand.grid(mouse = sprintf("CT%03d", 1:9), label = c("criterion-met", "criterion-unmet"),
    outcome = outcomes, design = c("whole_session", "five_fold"), stringsAsFactors = FALSE)
  support$portion <- ifelse(support$design == "whole_session", "whole", "heldout")
  support$position <- 4L
  support$stratum <- "combined"
  support$measure <- "choice_probability"
  support$blocks <- 100L + seq_len(nrow(support))
  support$n_sessions <- ifelse(support$design == "whole_session", 202L, 303L)
  report_fixture_write_csv(file.path(robustness, "support.csv"), support)

  list(root = normalizePath(root, mustWork = TRUE), data_root = normalizePath(data_root, mustWork = TRUE),
       output_root = file.path(root, "output"), exposure_source = file.path(classification, "exposure_source.csv"),
       latency_inference = file.path(engagement, "inference.csv"))
}

# Inputs: a logical condition and failure message. Stops when the check fails.
report_expect <- function(condition, message) {
  if (!isTRUE(condition)) stop(message, call. = FALSE)
}

# Inputs: Markdown text and surrounding section labels. Returns table rows
# between the labels, excluding the separator row.
report_md_table_rows <- function(text, section, next_section) {
  start <- regexpr(section, text, fixed = TRUE)[1L]
  if (start < 0L) return(character())
  end <- regexpr(next_section, substring(text, start + 1L), fixed = TRUE)[1L]
  excerpt <- if (end < 0L) substring(text, start) else substring(text, start, start + end)
  lines <- strsplit(excerpt, "\n", fixed = TRUE)[[1L]]
  lines[grepl("^\\|", lines) & !grepl("^\\|[-:| ]+\\|$", lines)]
}

# Inputs: Markdown text and two section markers. Returns the first section body.
report_section_text <- function(text, section, next_section) {
  start <- regexpr(section, text, fixed = TRUE)[1L]
  if (start < 0L) return("")
  rest <- substring(text, start + nchar(section))
  end <- regexpr(next_section, rest, fixed = TRUE)[1L]
  if (end < 0L) rest else substring(rest, 1L, end - 1L)
}

# Inputs: none. Builds fixture data, renders the report, and checks its
# structure, values, links, copied bytes, and safe failure behavior.
test_context_switch_report_render <- function() {
  fixture <- create_context_switch_report_fixture()
  module <- new.env(parent = globalenv())
  source("src/Rcode/render_context_switch_report.R", local = module)
  report_dir <- module$render_context_switch_report(fixture$data_root, fixture$output_root)
  report <- readLines(file.path(report_dir, "REPORT.md"), warn = FALSE)
  text <- paste(report, collapse = "\n")

  comparison_1bc <- report_section_text(text, "### 1B-C", "## Figure 2")
  for (weighting in c("Equal session", "Pooled blocks", "Equal mouse")) {
    report_expect(grepl(weighting, comparison_1bc, fixed = TRUE), paste("Missing CV weighting in Figure 1B-C", weighting))
  }
  expected_assets <- c("1A.png", "rmse_weightings.png", "session_rmse_by_model.png", "2A_combined.png", "2A.png", "2B.png",
    "3A.png", "4A.png", "4B.png", "choice_comparison_cohort.png", "paired_mouse_differences.png", "5C.png",
    "engagement_cohort_overview.png", "engagement_mouse_differences.png", "engagement_session_latency_cloud.png",
    "engagement_session_latency_cloud_after_omission.png", "engagement_session_latency_cloud_after_reward.png",
    "effect_estimates.png", "S1B.png", "behavioral_curves.png", "S2A.png")
  report_expect(identical(list.files(report_dir, pattern = "\\.png$"), sort(expected_assets)),
    "The report must contain the planned PNG assets, including both views of Figure 2A.")
  links <- regmatches(text, gregexpr("!?\\[[^]]*\\]\\([^)]*\\)", text, perl = TRUE))[[1L]]
  image_links <- links[grepl("\\.png", links)]
  linked_assets <- sub("^.*\\(([^)]*\\.png)\\)$", "\\1", image_links)
  report_expect(identical(linked_assets, expected_assets), "Figure and companion image references must follow the planned order.")
  report_expect(all(startsWith(image_links[linked_assets %in% c("2A_combined.png", "2A.png")], "![")),
    "Figure 2A must embed both views for comparison.")
  report_expect(all(!grepl("(^|[<(])(/|[A-Za-z]:)", image_links)), "Report image links must be relative.")
  companions <- c("engagement_session_latency_cloud_after_omission.png", "engagement_session_latency_cloud_after_reward.png",
    "behavioral_curves.png")
  report_expect(all(vapply(companions, function(name) grepl(paste0("\\[.*\\]\\(", name, "\\)"), text), logical(1))) &&
      !any(vapply(companions, function(name) grepl(paste0("!\\[[^]]*\\]\\(", name, "\\)"), text), logical(1))),
    "Companion PNGs must be linked by relative name.")
  for (name in c("rmse_weightings.png", "session_rmse_by_model.png", "choice_comparison_cohort.png",
                 "paired_mouse_differences.png", "engagement_mouse_differences.png",
                 "engagement_session_latency_cloud.png", "engagement_session_latency_cloud_after_omission.png",
                 "engagement_session_latency_cloud_after_reward.png", "effect_estimates.png", "behavioral_curves.png")) {
    source_path <- list.files(fixture$data_root, name, recursive = TRUE, full.names = TRUE)[1L]
    copied_path <- file.path(report_dir, name)
    report_expect(identical(readBin(source_path, "raw", n = file.info(source_path)$size),
                            readBin(copied_path, "raw", n = file.info(copied_path)$size)),
      paste("Copied bytes differ for", name))
  }

  section_3b <- report_section_text(text, "3B", "4A-B")
  rows_3b <- report_md_table_rows(text, "3B", "4A-B")
  mouse_3b <- rows_3b[grepl("CT001", rows_3b, fixed = TRUE)]
  total_3b <- rows_3b[grepl("Total", rows_3b, ignore.case = TRUE)]
  mouse_cells <- trimws(strsplit(mouse_3b[1L], "|", fixed = TRUE)[[1L]])
  total_cells <- trimws(strsplit(total_3b[1L], "|", fixed = TRUE)[[1L]])
  report_expect(nzchar(section_3b) && length(mouse_3b) == 1L && all(c("CT001", "2", "1") %in% mouse_cells) &&
      length(total_3b) == 1L && all(c("18", "9") %in% total_cells),
    "Figure 3B must show the compact per-mouse and total session counts.")
  report_expect(length(report_md_table_rows(text, "5D", "6A-C")) >= 11L,
    "Figure 5D must contain ten data rows and its header/separator.")
  five_d <- substring(text, regexpr("5D", text, fixed = TRUE)[1L], regexpr("6A-C", text, fixed = TRUE)[1L])
  report_expect(all(c("p_t_holm", "p_wilcoxon_holm") %in% unlist(regmatches(five_d, gregexpr("p_[A-Za-z_]+", five_d)))),
    "Figure 5D must include primary and secondary adjusted p columns.")
  report_expect(grepl("separate.*five-test|five-test.*separate", five_d, ignore.case = TRUE),
    "Figure 5D must state that each outcome has its own five-test family.")
  report_expect(grepl("\\+50 ms", text) && grepl("\\+190 ms", text) && grepl("\\+7 ms", text),
    "Latency contrasts must be converted from saved seconds to milliseconds in the report.")
  saved_latency <- utils::read.csv(fixture$latency_inference, check.names = FALSE)
  report_expect(saved_latency$mean_difference_s[1L] == .05, "The synthetic saved latency values must remain in seconds.")
  latency_source <- dirname(normalizePath(fixture$latency_inference, mustWork = TRUE))
  overview <- "engagement_cohort_overview.png"
  report_expect(tools::md5sum(file.path(latency_source, overview)) != tools::md5sum(file.path(report_dir, overview)),
    "Figure 6A must render from the paired values and inference rows, not copy the old descriptive PNG.")
  manifest <- utils::read.csv(file.path(report_dir, "sources.csv"))
  six_inputs <- manifest$input_path[startsWith(manifest$panel_id, "6A")]
  report_expect(all(file.path(latency_source, c("mouse_differences.csv", "inference.csv", "support.csv")) %in% six_inputs),
    "The report must identify the source tables used to draw Figure 6A.")
  six <- report_section_text(text, "## Figure 6A-C", "## Supporting Figure S1")
  report_expect(grepl("six secondary", six, ignore.case = TRUE) && grepl("single primary", six, ignore.case = TRUE),
    "The report must identify the single primary endpoint and six secondary endpoints.")
  sensitivity <- report_section_text(six, "Sensitivity check", "###")
  for (expected in c("0.5000", "0.0300", "0.0140", "0.0420", "0.0210")) {
    report_expect(grepl(expected, sensitivity, fixed = TRUE),
      paste("Expected a seven-endpoint Holm value computed from the fixture raw p-values:", expected))
  }
  rows_s2b <- report_md_table_rows(text, "S2B", "Sources")
  row_s2b <- rows_s2b[grepl("CT001", rows_s2b, fixed = TRUE)]
  report_expect(length(row_s2b) >= 2L && any(grepl("101", row_s2b, fixed = TRUE) & grepl("202", row_s2b, fixed = TRUE)) &&
      any(grepl("137", row_s2b, fixed = TRUE) & grepl("303", row_s2b, fixed = TRUE)),
    "S2B must show the exact whole-session and held-out block/session cells for CT001.")

  preserved_dir <- file.path(fixture$output_root, "context_switch_report_preserved")
  dir.create(preserved_dir, recursive = TRUE, showWarnings = FALSE)
  sentinel <- file.path(preserved_dir, "REPORT.md")
  writeLines("keep prior report", sentinel)
  before <- readBin(sentinel, "raw", n = file.info(sentinel)$size)
  unlink(fixture$exposure_source)
  message <- tryCatch({module$render_context_switch_report(fixture$data_root, fixture$output_root); ""}, error = conditionMessage)
  report_expect(grepl("3A", message, fixed = TRUE) && grepl(fixture$exposure_source, message, fixed = TRUE),
    "A missing 3A input must identify its panel and source path.")
  after <- readBin(sentinel, "raw", n = file.info(sentinel)$size)
  report_expect(identical(before, after), "A failed render must preserve the prior report.")
}

# Inputs: none. Reuse latency tables from the existing fixture. An unavailable
# secondary endpoint remains in both inference families and gets its own
# reason on the six-panel overview rather than borrowing a working endpoint.
test_context_switch_partial_latency_render <- function() {
  fixture <- create_context_switch_report_fixture()
  module <- new.env(parent = globalenv())
  source("src/Rcode/render_context_switch_report.R", local = module)
  current <- dirname(fixture$latency_inference)
  inference <- utils::read.csv(fixture$latency_inference)
  differences <- utils::read.csv(file.path(current, "mouse_differences.csv"))
  support <- utils::read.csv(file.path(current, "support.csv"))
  missing <- inference$endpoint == "after_omission"
  unavailable <- c("mean_difference_s", "ci_lower_s", "ci_upper_s", "d_z", "p_t_raw", "p_t_holm",
                   "p_wilcoxon_raw", "p_wilcoxon_holm")
  inference[missing, unavailable] <- NA_real_
  inference$n_paired[missing] <- 0L
  reason <- "No immediately following eligible choices after correct omissions."
  inference$unavailable_reason <- ifelse(missing, reason, "")
  differences <- differences[differences$endpoint != "after_omission", ]
  support <- support[support$endpoint != "after_omission", ]
  plot <- module$plot_engagement_overview(differences, inference, support)
  facets <- ggplot2::ggplot_build(plot)$layout$layout$endpoint
  report_expect(nrow(inference) == 7L && length(facets) == 6L && "after_omission" %in% facets,
    "Figure 6A must preserve six facets, including the unavailable endpoint, while inference retains all seven.")
  labels <- module$engagement_overview_inference_text(inference)
  report_expect(grepl(reason, labels[missing], fixed = TRUE), "Unavailable latency facets must show the actual reason.")
  rows <- module$report_latency_holm_table(inference)
  report_expect(length(rows) == 9L && any(grepl("After omission.*unavailable", rows)),
    "The seven-endpoint Holm sensitivity must keep the unsupported endpoint and its unavailable result.")
  first <- inference$endpoint == "overall_median"
  all_seven <- stats::p.adjust(inference$p_t_raw, "holm", n = 7L)
  report_expect(any(grepl(sprintf("%.4f", all_seven[first]), rows[grepl("All choices: median", rows)], fixed = TRUE)),
    "Missing results must retain a seven-test denominator for the sensitivity calculation.")
}

# Inputs: none. Writes a synthetic completed CV run with an incomplete M3.
# Reports the exact held-out block and convergence coverage, with RMSE in choices.
test_context_switch_incomplete_prediction_render <- function() {
  module <- new.env(parent = globalenv())
  source("src/Rcode/render_context_switch_report.R", local = module)
  dir.create(".cache", showWarnings = FALSE)
  directory <- tempfile("incomplete CV ", tmpdir = ".cache")
  stopifnot(dir.create(directory))
  on.exit(unlink(directory, recursive = TRUE))
  scores <- data.frame(model_id = c("M3", "M5"), status = c("incomplete", "complete"),
    n_scored = c(2L, 6L), n_expected = 6L, rmse_equal_session = c(NA_real_, 4.23),
    rmse_pooled_blocks = c(NA_real_, 4.1), rmse_equal_mouse = c(NA_real_, 4.3))
  diagnostics <- data.frame(model_id = c(rep("M3", 4L), "M5"),
    fit_scope = c(rep("fold", 3L), "full_data", "fold"),
    status = c("ok", rep("convergence_warning", 3L), "ok"))
  utils::write.csv(scores, file.path(directory, "model_scores.csv"), row.names = FALSE)
  utils::write.csv(diagnostics, file.path(directory, "diagnostics.csv"), row.names = FALSE)
  saveRDS(list(files_sha256 = module$tts_cv_sha256(directory, c("model_scores.csv", "diagnostics.csv"))),
    file.path(directory, "complete.rds"))
  digest <- unname(module$tts_cv_sha256(directory, "complete.rds"))
  saved <- list(stages = list(cv = directory), stage_marker_sha256 = stats::setNames(digest, directory))
  text <- module$rerun_cv_text(saved, data.frame())
  report_expect(any(grepl("M3 RMSE is unavailable.*2 of 6 held-out blocks", text)) &&
      any(grepl("2 of 3 M3 fold fits.*convergence", text)) &&
      any(grepl("| M3 | Unavailable | 2 / 6 |", text, fixed = TRUE)) &&
      any(grepl("| M5 | 4.230 | 6 / 6 |", text, fixed = TRUE)),
    "Figure 1B-C must report incomplete M3 coverage and convergence alongside available RMSE.")

  scores <- rbind(scores, transform(scores[2L, ], model_id = "M1", rmse_equal_session = 4.11),
                  transform(scores[2L, ], model_id = "M2", rmse_equal_session = 4.12))
  scores$n_common <- 2L
  scores$rmse_common_equal_session <- c(4.21, 4.22, 4.23, 4.24)
  diagnostics$fold <- c(1L, 2L, 3L, NA_integer_, 1L)
  diagnostics$selected_optimizer <- c("nloptwrap", NA, NA, NA, NA)
  diagnostics$converged <- c(TRUE, FALSE, FALSE, FALSE, TRUE)
  diagnostics$n_scored <- c(2L, 0L, 0L, 0L, 2L)
  diagnostics$n_test <- c(2L, 2L, 2L, 0L, 2L)
  diagnostics$first_optimizer <- c(rep("nloptwrap", 4L), NA)
  diagnostics$first_status <- diagnostics$status
  diagnostics$retry_optimizer <- NA_character_
  diagnostics$retry_status <- NA_character_
  diagnostics <- rbind(diagnostics,
    transform(diagnostics[1L, ], model_id = "M1", fold = 2L, selected_optimizer = "bobyqa",
      first_status = "convergence_warning", retry_optimizer = "bobyqa", retry_status = "ok"),
    transform(diagnostics[1L, ], model_id = "M2", status = "warning", converged = FALSE,
      first_status = "convergence_warning", retry_optimizer = "bobyqa", retry_status = "convergence_warning"))
  utils::write.csv(scores, file.path(directory, "model_scores.csv"), row.names = FALSE)
  utils::write.csv(diagnostics, file.path(directory, "diagnostics.csv"), row.names = FALSE)
  saveRDS(list(files_sha256 = module$tts_cv_sha256(directory, c("model_scores.csv", "diagnostics.csv"))),
    file.path(directory, "complete.rds"))
  saved$stage_marker_sha256[[directory]] <- unname(module$tts_cv_sha256(directory, "complete.rds"))
  text <- paste(module$rerun_cv_text(saved, data.frame()), collapse = "\n")
  report_expect(grepl("M1[^\n]*retry[^\n]*2", text, ignore.case = TRUE) &&
      grepl("M2[^\n]*warn[^\n]*1", text, ignore.case = TRUE) &&
      grepl("common[ -]blocks?", text, ignore.case = TRUE) && grepl("4.210", text, fixed = TRUE),
    "Figure 1B-C must show retry and warning evidence even with primary RMSE, and label common-block scores.")
}

if (sys.nframe() == 0L) {
  test_context_switch_incomplete_prediction_render()
  test_context_switch_report_render()
  test_context_switch_partial_latency_render()
}
