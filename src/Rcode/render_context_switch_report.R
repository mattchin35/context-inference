# Assemble the first-pass report from the approved, completed source runs.

report_renderer_file <- NULL
for (.report_frame in rev(sys.frames())) {
  if (!is.null(.report_frame$ofile)) {
    report_renderer_file <- normalizePath(.report_frame$ofile, mustWork = TRUE)
    break
  }
}
if (is.null(report_renderer_file)) {
  .report_argument <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(.report_argument)) {
    report_renderer_file <- sub("^--file=", "", .report_argument[1L])
    if (!file.exists(report_renderer_file)) report_renderer_file <- gsub("~+~", " ", report_renderer_file, fixed = TRUE)
    report_renderer_file <- normalizePath(report_renderer_file, mustWork = TRUE)
  }
}
if (is.null(report_renderer_file)) stop("Could not locate the report renderer script.", call. = FALSE)
report_renderer_dir <- dirname(report_renderer_file)
source(file.path(report_renderer_dir, "plot_context_switch_report_main.R"), local = TRUE)
source(file.path(report_renderer_dir, "plot_context_switch_report_support.R"), local = TRUE)
source(file.path(report_renderer_dir, "plot_tts_session_order.R"), local = TRUE)

report_version <- "context_switch_report_v1"
report_example_sessions <- c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121")

# Input: data_root path to contextProjectData. Returns fixed source paths keyed
# by panel and table/image role, without checking whether they exist.
report_source_paths <- function(data_root) {
  cross <- file.path(data_root, "cross_mouse_analysis")
  cv_run <- file.path(cross, "tts_cv/tts_cv_2026-12-09_095511")
  criterion_run <- file.path(cross, "tts_criterion/tts_criterion_2026-12-09_133326")
  classification_run <- file.path(cross, "tts_session_classification/tts_session_classification_2026-12-14_201957")
  choice_run <- file.path(cross, "context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539")
  engagement_run <- file.path(cross, "context_switch_engagement/context_switch_engagement_2026-12-16_184058")
  heldout_run <- file.path(cross, "context_switch_heldout/context_switch_heldout_2026-12-16_081947")
  list(
    trials = file.path(data_root, "CT024/CT024_20260609_latent_inference/processed/CT024_2026-06-09_143852_trials.csv"),
    cv_run = cv_run,
    cv_figures = file.path(cv_run, "figures/report_2026-12-09_103738"),
    model_scores = file.path(cv_run, "model_scores.csv"),
    session_plot_data = file.path(cross, "tts_criterion/tts_criterion_2026-12-09_131519/figures/criterion_report_2026-12-09_131543/session_plot_data.csv"),
    criterion_features = file.path(criterion_run, "features.csv"),
    slope_summary = file.path(criterion_run, "figures/criterion_report_2026-12-09_133459/slope_condition_summary.csv"),
    slope_crossings = file.path(criterion_run, "figures/criterion_report_2026-12-09_133459/slope_condition_crossings.csv"),
    classification_figures = file.path(classification_run, "figures/tts_session_classification_2026-12-14_201958"),
    session_order_figures = file.path(classification_run, "figures/session_order/tts_session_classification_2026-12-15_114538"),
    choice_run = choice_run,
    choice_figures = file.path(choice_run, "figures"),
    engagement_run = engagement_run,
    heldout_run = heldout_run,
    heldout_figures = file.path(heldout_run, "figures/heldout_figures_2026-12-16_082016"),
    robustness_run = file.path(cross, "context_switch_heldout/context_switch_robustness_2026-12-16_083901")
  )
}

# Inputs: fixed path list. Returns one row per report input with panel, source
# path, producing script/function, and a destination basename for copied PNGs.
report_source_inventory <- function(paths) {
  # Inputs: panel ID, fixed path, producing script/function, and optional
  # copied asset name. Returns one inventory row for all renderer operations.
  row <- function(panel, path, producer, asset = "") {
    data.frame(panel_id = panel, input_path = path, producer = producer, asset = asset,
      stringsAsFactors = FALSE)
  }
  do.call(rbind, list(
    row("1A", paths$trials, "plot_report_trial_strip"),
    row("1B", file.path(paths$cv_figures, "rmse_weightings.png"), "plot_tts_cv.R", "rmse_weightings.png"),
    row("1B-C", paths$model_scores, "run_tts_cv.R"),
    row("1C", file.path(paths$cv_figures, "session_rmse_by_model.png"), "plot_tts_cv.R", "session_rmse_by_model.png"),
    row("2A", paths$session_plot_data, "criterion_session_plot_data"),
    row("2B", paths$criterion_features, "run_tts_criterion.R"),
    row("2B", paths$slope_summary, "criterion_slope_condition_summary"),
    row("2B", paths$slope_crossings, "criterion_slope_condition_crossings"),
    row("3A", file.path(paths$classification_figures, "exposure_source.csv"), "plot_tts_session_classification.R"),
    row("3A", file.path(paths$classification_figures, "exposure_cutoffs.csv"), "plot_tts_session_classification.R"),
    row("3A", file.path(paths$choice_run, "labels.csv"), "run_context_switch_choice_comparison.R"),
    row("3B", file.path(paths$session_order_figures, "mouse_groups.csv"), "summarize_session_order"),
    row("4A", file.path(paths$session_order_figures, "session_points.csv"), "summarize_session_order"),
    row("4B", file.path(paths$session_order_figures, "mouse_differences.csv"), "compare_session_order"),
    row("4B", file.path(paths$session_order_figures, "cohort_comparison.csv"), "compare_session_order"),
    row("5A", file.path(paths$choice_figures, "choice_comparison_cohort.png"), "plot_context_switch_choice_comparison.R", "choice_comparison_cohort.png"),
    row("5B", file.path(paths$choice_figures, "paired_mouse_differences.png"), "plot_context_switch_choice_comparison.R", "paired_mouse_differences.png"),
    row("5C", file.path(paths$choice_run, "mouse_differences.csv"), "run_context_switch_choice_comparison.R"),
    row("5D", file.path(paths$choice_run, "inference.csv"), "infer_context_switch_choices"),
    row("6A", file.path(paths$engagement_run, "engagement_cohort_overview.png"), "plot_context_switch_engagement.R", "engagement_cohort_overview.png"),
    row("6B", file.path(paths$engagement_run, "engagement_mouse_differences.png"), "plot_context_switch_engagement.R", "engagement_mouse_differences.png"),
    row("6C", file.path(paths$engagement_run, "engagement_session_latency_cloud.png"), "plot_context_switch_engagement.R", "engagement_session_latency_cloud.png"),
    row("6C", file.path(paths$engagement_run, "engagement_session_latency_cloud_after_omission.png"), "plot_context_switch_engagement.R", "engagement_session_latency_cloud_after_omission.png"),
    row("6C", file.path(paths$engagement_run, "engagement_session_latency_cloud_after_reward.png"), "plot_context_switch_engagement.R", "engagement_session_latency_cloud_after_reward.png"),
    row("6A-C", file.path(paths$engagement_run, "inference.csv"), "summarize_engagement_cohort"),
    row("6A-C", file.path(paths$engagement_run, "support.csv"), "engagement_cohort_support"),
    row("6A-C", file.path(paths$engagement_run, "session_counts.csv"), "summarize_engagement_cohort"),
    row("S1A", file.path(paths$heldout_figures, "effect_estimates.png"), "plot_context_switch_heldout.R", "effect_estimates.png"),
    row("S1B", file.path(paths$heldout_run, "reference_inference.csv"), "run_context_switch_heldout.R"),
    row("S1B", file.path(paths$heldout_run, "split_inference.csv"), "run_context_switch_heldout.R"),
    row("S1", file.path(paths$heldout_figures, "behavioral_curves.png"), "plot_context_switch_heldout.R", "behavioral_curves.png"),
    row("S2A", file.path(paths$robustness_run, "influence_omissions.csv"), "context_switch_robustness_checks.R"),
    row("S2A", file.path(paths$robustness_run, "omissions.csv"), "context_switch_robustness_checks.R"),
    row("S2B", file.path(paths$robustness_run, "support.csv"), "context_switch_robustness_checks.R")
  ))
}

# Input: report source inventory from report_source_inventory(). Stops before
# output creation when a required source is missing and names its panel/path.
report_validate_sources <- function(inventory) {
  missing <- which(!file.exists(inventory$input_path))
  if (length(missing)) {
    row <- inventory[missing[1L], ]
    stop("Missing source for panel ", row$panel_id, ": ", row$input_path, call. = FALSE)
  }
  inventory
}

# Inputs: one existing CSV path and panel ID. Returns a data.frame with saved
# column names retained; errors identify the panel and input path.
report_read_csv <- function(path, panel) {
  tryCatch(utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE),
    error = function(condition) stop("Could not read source for panel ", panel, ": ", path,
                                    " (", conditionMessage(condition), ")", call. = FALSE))
}

# Inputs: named table and required column names. Stops with a panel and source
# path when the saved table does not match its expected contract.
report_require_columns <- function(table, columns, panel, path) {
  missing <- setdiff(columns, names(table))
  if (length(missing)) stop("Invalid source for panel ", panel, ": ", path,
                            " (missing columns: ", paste(missing, collapse = ", "), ")", call. = FALSE)
  invisible(NULL)
}

# Input: existing output root. Returns a unique dated report directory name.
report_new_directory_name <- function(output_root) {
  stamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  stem <- paste0("context_switch_report_", stamp)
  candidate <- stem
  suffix <- 1L
  while (file.exists(file.path(output_root, candidate))) {
    candidate <- paste0(stem, "_", suffix)
    suffix <- suffix + 1L
  }
  candidate
}

# Inputs: ggplot, destination path, and inches. Writes a white-background PNG.
# Returns invisibly the written destination path.
report_save_plot <- function(plot, path, width, height) {
  ggplot2::ggsave(path, plot = plot, width = width, height = height, units = "in", dpi = 180, bg = "white")
}

# Inputs: markdown headers and rectangular character rows. Returns a Markdown
# pipe table with one header and separator row.
report_markdown_table <- function(headers, rows) {
  # Input: one character vector. Returns one Markdown pipe-table row.
  line <- function(cells) paste0("| ", paste(cells, collapse = " | "), " |")
  c(line(headers), line(rep("---", length(headers))), apply(rows, 1L, line))
}

# Inputs: finite numeric value and decimal digits. Returns signed text.
report_format_signed <- function(value, digits = 2L) {
  if (!is.finite(value)) return("unavailable")
  formatC(value, format = "f", digits = digits, flag = "+")
}

# Inputs: one latency seconds value. Returns a signed whole-number ms label.
report_format_ms <- function(seconds) {
  if (!is.finite(seconds)) return("unavailable")
  paste0(report_format_signed(seconds * 1000, 0L), " ms")
}

# Inputs: existing contextProjectData directory and output-root path. Returns
# the new report directory after writing figures, tables, links, script snapshots,
# REPORT.md and run log. Saved latency values remain in seconds.
render_context_switch_report <- function(data_root, output_root) {
  if (!is.character(data_root) || length(data_root) != 1L || !dir.exists(data_root)) {
    stop("data_root must be one existing contextProjectData directory.", call. = FALSE)
  }
  if (!is.character(output_root) || length(output_root) != 1L || is.na(output_root) || !nzchar(output_root)) {
    stop("output_root must be one nonempty path.", call. = FALSE)
  }
  data_root <- normalizePath(data_root, mustWork = TRUE)
  paths <- report_source_paths(data_root)
  input_manifest <- report_validate_sources(report_source_inventory(paths))

  tables <- list(
    trials = report_read_csv(paths$trials, "1A"),
    model_scores = report_read_csv(paths$model_scores, "1B-C"),
    session_plot_data = report_read_csv(paths$session_plot_data, "2A"),
    criterion_features = report_read_csv(paths$criterion_features, "2B"),
    slope_summary = report_read_csv(paths$slope_summary, "2B"),
    slope_crossings = report_read_csv(paths$slope_crossings, "2B"),
    exposure_source = report_read_csv(file.path(paths$classification_figures, "exposure_source.csv"), "3A"),
    exposure_cutoffs = report_read_csv(file.path(paths$classification_figures, "exposure_cutoffs.csv"), "3A"),
    labels = report_read_csv(file.path(paths$choice_run, "labels.csv"), "3A"),
    mouse_groups = report_read_csv(file.path(paths$session_order_figures, "mouse_groups.csv"), "3B"),
    session_points = report_read_csv(file.path(paths$session_order_figures, "session_points.csv"), "4A"),
    order_differences = report_read_csv(file.path(paths$session_order_figures, "mouse_differences.csv"), "4B"),
    order_cohort = report_read_csv(file.path(paths$session_order_figures, "cohort_comparison.csv"), "4B"),
    choice_differences = report_read_csv(file.path(paths$choice_run, "mouse_differences.csv"), "5C"),
    choice_inference = report_read_csv(file.path(paths$choice_run, "inference.csv"), "5D"),
    latency_inference = report_read_csv(file.path(paths$engagement_run, "inference.csv"), "6A-C"),
    latency_support = report_read_csv(file.path(paths$engagement_run, "support.csv"), "6A-C"),
    latency_counts = report_read_csv(file.path(paths$engagement_run, "session_counts.csv"), "6A-C"),
    reference_inference = report_read_csv(file.path(paths$heldout_run, "reference_inference.csv"), "S1B"),
    split_inference = report_read_csv(file.path(paths$heldout_run, "split_inference.csv"), "S1B"),
    influence = report_read_csv(file.path(paths$robustness_run, "influence_omissions.csv"), "S2A"),
    omissions = report_read_csv(file.path(paths$robustness_run, "omissions.csv"), "S2A"),
    robustness_support = report_read_csv(file.path(paths$robustness_run, "support.csv"), "S2B")
  )
  tables$labels$rule_version <- as.character(tables$labels$rule_version)
  report_require_columns(tables$model_scores, c("model_id", "rmse_equal_session"), "1B-C", paths$model_scores)
  report_require_columns(tables$labels, c("mouse", "session", "label", "n_eligible", "B", "A", "residual_iqr",
    "slope_pass", "intercept_pass", "iqr_pass", "rule_id", "rule_version"), "3A", file.path(paths$choice_run, "labels.csv"))
  report_require_columns(tables$mouse_groups, c("mouse", "label", "n_sessions"), "3B", file.path(paths$session_order_figures, "mouse_groups.csv"))
  report_require_columns(tables$order_cohort, c("n_paired", "mean_difference", "ci_lower", "ci_upper",
    "median_difference", "q1_difference", "q3_difference"), "4B", file.path(paths$session_order_figures, "cohort_comparison.csv"))
  report_require_columns(tables$choice_inference, c("outcome", "contrast", "n_paired", "mean_pp", "ci_lower_pp",
    "ci_upper_pp", "d_z", "p_t_holm", "p_wilcoxon_holm"), "5D", file.path(paths$choice_run, "inference.csv"))
  report_require_columns(tables$latency_inference, c("endpoint", "n_paired", "mean_difference_s", "ci_lower_s", "ci_upper_s"),
    "6A-C", file.path(paths$engagement_run, "inference.csv"))
  report_require_columns(tables$latency_support, c("scope", "label", "endpoint", "measure", "n_mice", "n_sessions",
    "total_count", "median_count", "min_count", "max_count"), "6A-C", file.path(paths$engagement_run, "support.csv"))
  report_require_columns(tables$latency_counts, c("n_uncoded", "n_no_choice"), "6A-C", file.path(paths$engagement_run, "session_counts.csv"))

  output_root <- normalizePath(output_root, mustWork = FALSE)
  if (!dir.exists(output_root) && !dir.create(output_root, recursive = TRUE, showWarnings = FALSE)) {
    stop("Could not create output root: ", output_root, call. = FALSE)
  }
  final_name <- report_new_directory_name(output_root)
  stage <- tempfile(pattern = ".context_switch_report_stage_", tmpdir = output_root)
  if (!dir.create(stage)) stop("Could not create report staging directory under: ", output_root, call. = FALSE)
  on.exit(if (dir.exists(stage)) unlink(stage, recursive = TRUE), add = TRUE)

  warning_messages <- character()
  withCallingHandlers({
    image_inventory <- input_manifest[nzchar(input_manifest$asset), ]
    for (image_index in seq_len(nrow(image_inventory))) {
      source_path <- image_inventory$input_path[image_index]
      target <- file.path(stage, image_inventory$asset[image_index])
      if (!file.copy(source_path, target, overwrite = FALSE)) {
        stop("Could not copy source for panel ", image_inventory$panel_id[image_index], ": ", source_path, call. = FALSE)
      }
    }

    plot_paths <- c(`1A` = "1A.png", `2A` = "2A.png", `2B` = "2B.png", `3A` = "3A.png",
      `4A` = "4A.png", `4B` = "4B.png", `5C` = "5C.png", `S1B` = "S1B.png", `S2A` = "S2A.png")
    plots <- list(
      `1A` = plot_report_trial_strip(tables$trials, 3L),
      `2A` = plot_report_example_fit(tables$session_plot_data, 3L),
      `2B` = plot_report_penalty_slopes(tables$criterion_features),
      `3A` = plot_report_rule_features(tables$exposure_source, tables$exposure_cutoffs, report_example_sessions),
      `4A` = plot_report_timeline(tables$session_points),
      `4B` = session_order_difference_plot(tables$order_differences, tables$order_cohort),
      `5C` = plot_report_choice_averages(tables$choice_differences),
      `S1B` = plot_report_split_averages(tables$reference_inference, tables$split_inference),
      `S2A` = plot_report_omissions(tables$influence, tables$omissions)
    )
    dimensions <- list(`1A` = c(10, 3.8), `2A` = c(9, 5), `2B` = c(7.5, 6.5), `3A` = c(9, 5.5),
      `4A` = c(8, 5), `4B` = c(8, 6), `5C` = c(9, 6), `S1B` = c(11, 6), `S2A` = c(11, 8))
    for (panel in names(plots)) {
      report_save_plot(plots[[panel]], file.path(stage, plot_paths[[panel]]), dimensions[[panel]][1L], dimensions[[panel]][2L])
    }

    additive <- tables$criterion_features[tables$criterion_features$status == "ok" &
      tables$criterion_features$model_formula == "rewards_plus_side" &
      tables$criterion_features$lambda_choice %in% c("lambda.min", "lambda.1se"),
      c("mouse", "session", "lambda_choice", "average_reward_slope")]
    minimum <- additive[additive$lambda_choice == "lambda.min", c("mouse", "session", "average_reward_slope")]
    one_se <- additive[additive$lambda_choice == "lambda.1se", c("mouse", "session", "average_reward_slope")]
    names(minimum)[3L] <- "minimum"
    names(one_se)[3L] <- "one_se"
    paired_slopes <- merge(minimum, one_se, by = c("mouse", "session"))
    if (anyDuplicated(paired_slopes[c("mouse", "session")])) stop("Duplicate paired additive slopes in source for panel 2B.", call. = FALSE)
    minimum_pass <- abs(paired_slopes$minimum) < .5
    one_se_pass <- abs(paired_slopes$one_se) < .5
    zero_pairs <- sum(paired_slopes$minimum == 0 & paired_slopes$one_se == 0)
    mixed_rmse <- tables$model_scores$rmse_equal_session[tables$model_scores$model_id != "M5"]
    if (length(mixed_rmse) != 6L) stop("Expected six non-M5 models in source for panel 1B-C.", call. = FALSE)
    worked_fit_rows <- tables$session_plot_data[tables$session_plot_data$mouse == "CT024" &
      tables$session_plot_data$session == report_example_sessions[1L] &
      tables$session_plot_data$model_formula == "rewards_plus_side" & tables$session_plot_data$lambda_choice == "lambda.min", ]
    worked_blocks <- worked_fit_rows[worked_fit_rows$row_type == "block", ]
    occupied_fit_coordinates <- unique(worked_blocks[c("side", "nrew", "tts")])

    # Build the report's count and inference tables from their saved rows.
    group_counts <- tables$mouse_groups[tables$mouse_groups$label %in% c("criterion-met", "criterion-unmet"), ]
    if (anyDuplicated(group_counts[c("mouse", "label")])) stop("Duplicate mouse/label rows in source for panel 3B.", call. = FALSE)
    mice <- sort(unique(group_counts$mouse))
    met_rows <- group_counts[group_counts$label == "criterion-met", ]
    unmet_rows <- group_counts[group_counts$label == "criterion-unmet", ]
    met <- met_rows$n_sessions[match(mice, met_rows$mouse)]
    unmet <- unmet_rows$n_sessions[match(mice, unmet_rows$mouse)]
    count_rows <- rbind(cbind(mice, met, unmet), c("Total", sum(met, na.rm = TRUE), sum(unmet, na.rm = TRUE)))
    table_3b <- report_markdown_table(c("Mouse", "Criterion met", "Criterion unmet"), count_rows)
    session_total <- sum(met, na.rm = TRUE) + sum(unmet, na.rm = TRUE)

    choice_order <- c(paste0("choice_", 1:4), "average")
    outcome_order <- c("switch_persistence", "post_first_correct_accuracy")
    selected_inference <- tables$choice_inference[tables$choice_inference$outcome %in% outcome_order &
      tables$choice_inference$contrast %in% choice_order, ]
    selected_inference$outcome <- factor(selected_inference$outcome, levels = outcome_order)
    selected_inference$contrast <- factor(selected_inference$contrast, levels = choice_order)
    selected_inference <- selected_inference[order(selected_inference$outcome, selected_inference$contrast), ]
    if (nrow(selected_inference) != 10L) stop("Expected ten rows in source for panel 5D.", call. = FALSE)
    outcome_names <- c(switch_persistence = "Previous-side choice", post_first_correct_accuracy = "Post-first-correct accuracy")
    contrast_names <- c(choice_1 = "Choice 1", choice_2 = "Choice 2", choice_3 = "Choice 3", choice_4 = "Choice 4",
      average = "Average, choices 1-4")
    five_d_rows <- cbind(unname(outcome_names[as.character(selected_inference$outcome)]),
      unname(contrast_names[as.character(selected_inference$contrast)]),
      as.character(selected_inference$n_paired), sprintf("%.2f", selected_inference$mean_pp),
      sprintf("[%.2f, %.2f]", selected_inference$ci_lower_pp, selected_inference$ci_upper_pp),
      sprintf("%.2f", selected_inference$d_z), format.pval(selected_inference$p_t_holm, digits = 3L),
      format.pval(selected_inference$p_wilcoxon_holm, digits = 3L))
    table_5d <- report_markdown_table(c("Outcome", "Contrast", "Paired n", "Mean difference (pp)",
      "Pointwise 95% t interval (pp)", "Paired d_z", "p_t_holm", "p_wilcoxon_holm"), five_d_rows)

    support_four <- report_choice4_support(tables$robustness_support)
    # Inputs: saved design/portion IDs and a title. Returns one nine-row table
    # with four block/session cells per mouse.
    make_design_table <- function(design, portion, title) {
      selected <- support_four[support_four$design == design & support_four$portion == portion, ]
      cell_keys <- expand.grid(label = c("criterion-met", "criterion-unmet"), outcome = outcome_order,
        stringsAsFactors = FALSE)
      names(cell_keys)[1L] <- "label"
      mice_rows <- sort(unique(selected$mouse))
      rows <- matrix("", nrow = length(mice_rows), ncol = nrow(cell_keys) + 1L)
      rows[, 1L] <- mice_rows
      for (mouse_index in seq_along(mice_rows)) {
        for (cell_index in seq_len(nrow(cell_keys))) {
          match_row <- selected[selected$mouse == mice_rows[mouse_index] & selected$label == cell_keys$label[cell_index] &
            selected$outcome == cell_keys$outcome[cell_index], ]
          if (nrow(match_row) != 1L) stop("Expected one source cell per mouse and label for panel S2B.", call. = FALSE)
          rows[mouse_index, cell_index + 1L] <- sprintf("%s blocks / %s sessions", match_row$blocks, match_row$n_sessions)
        }
      }
      outcome_names <- c(switch_persistence = "Previous-side choice", post_first_correct_accuracy = "Post-first-correct accuracy")
      headers <- c("Mouse", paste(cell_keys$label, outcome_names[cell_keys$outcome], sep = " / "))
      c(paste0("#### ", title), report_markdown_table(headers, rows), "")
    }
    table_s2b <- c(make_design_table("whole_session", "whole", "Whole-session choice 4"),
      make_design_table("five_fold", "heldout", "Five-fold held-out choice 4"))
    source_links <- c("- [`sources.csv`](sources.csv) lists each panel's input path and producing function or script.",
      vapply(which(!nzchar(input_manifest$asset)), function(index) {
        row <- input_manifest[index, ]
        sprintf("- Panel %s: [%s](<%s>) (%s).", row$panel_id, basename(row$input_path), row$input_path, row$producer)
      }, character(1)))

    labels <- tables$labels[tables$labels$session %in% report_example_sessions & tables$labels$rule_id == "fitted_primary" &
      tables$labels$rule_version == "1", ]
    if (nrow(labels) != 2L) stop("The two worked sessions are missing from source for panel 3A.", call. = FALSE)
    labels <- labels[match(report_example_sessions, labels$session), ]
    # Input: one worked-session row. Returns whether all saved rule flags pass.
    label_status <- function(row) {
      if (all(c(row$slope_pass, row$intercept_pass, row$iqr_pass))) "passed" else "did not pass"
    }
    rule_text <- sprintf("June 9 %s the rule (B=%g, A=%g, residual IQR=%g, %d blocks). June 1 %s (B=%g, A=%g, residual IQR=%g, %d blocks).",
      label_status(labels[1L, ]), labels$B[1L], labels$A[1L], labels$residual_iqr[1L], labels$n_eligible[1L],
      label_status(labels[2L, ]), labels$B[2L], labels$A[2L], labels$residual_iqr[2L], labels$n_eligible[2L])

    order_row <- tables$order_cohort[1L, ]
    choice_averages <- tables$choice_inference[tables$choice_inference$contrast == "average" &
      tables$choice_inference$outcome %in% outcome_order, ]
    choice_averages <- choice_averages[match(outcome_order, choice_averages$outcome), ]
    average_text <- sprintf("Whole-session four-choice differences: previous-side persistence %s pp, accuracy after first correct %s pp (n=%d paired mice for each).",
      report_format_signed(choice_averages$mean_pp[1L]), report_format_signed(choice_averages$mean_pp[2L]),
      min(choice_averages$n_paired))
    # Input: saved latency endpoint ID. Returns its saved inference row.
    latency_row <- function(endpoint) tables$latency_inference[tables$latency_inference$endpoint == endpoint, , drop = FALSE]
    primary_latency <- latency_row("overall_median")
    omission_latency <- latency_row("after_omission")
    reward_latency <- latency_row("after_reward")
    subtraction_latency <- latency_row("post_omission_minus_reward")
    if (any(vapply(list(primary_latency, omission_latency, reward_latency, subtraction_latency), nrow, integer(1)) != 1L)) {
      stop("Missing required latency endpoints in source for panel 6A-C.", call. = FALSE)
    }
    excluded_uncoded <- sum(tables$latency_counts$n_uncoded, na.rm = TRUE)
    excluded_no_choice <- sum(tables$latency_counts$n_no_choice, na.rm = TRUE)

    latency_support_specs <- data.frame(endpoint = c("overall_median", "overall_iqr", "first_correct", "after_omission",
      "after_reward", "after_incorrect", "post_omission_minus_reward", "post_omission_minus_reward"),
      measure = c("all_choices", "all_choices", "first_correct", "after_omission", "after_reward", "after_incorrect",
        "n_post_omission", "n_post_reward"),
      display = c("Overall median", "Overall IQR", "First correct", "After omission", "After reward", "After incorrect",
        "Omission-minus-reward component: post-omission", "Omission-minus-reward component: post-reward"), stringsAsFactors = FALSE)
    support_rows <- list()
    for (spec_index in seq_len(nrow(latency_support_specs))) {
      spec <- latency_support_specs[spec_index, ]
      matching <- tables$latency_support[tables$latency_support$scope == "paired" &
        tables$latency_support$endpoint == spec$endpoint & tables$latency_support$measure == spec$measure &
        tables$latency_support$label %in% c("criterion-met", "criterion-unmet"), ]
      for (label in c("criterion-met", "criterion-unmet")) {
        row <- matching[matching$label == label, , drop = FALSE]
        if (nrow(row) == 1L) {
          support_rows[[length(support_rows) + 1L]] <- c(spec$display, label, as.character(row$n_mice),
            as.character(row$n_sessions), sprintf("%s-%s", row$min_count, row$max_count))
        }
      }
    }
    latency_support_table <- report_markdown_table(c("Endpoint", "Criterion group", "Paired mice", "Sessions", "Timed-trial range"),
      if (length(support_rows)) do.call(rbind, support_rows) else matrix(character(), ncol = 5L))

    # Input: component measure ID. Returns its support counts for each label.
    subtraction_counts <- function(measure) {
      selected <- tables$latency_support[tables$latency_support$scope == "paired" &
        tables$latency_support$endpoint == "post_omission_minus_reward" &
        tables$latency_support$measure == measure & tables$latency_support$label %in% c("criterion-met", "criterion-unmet"), ]
      paste(vapply(c("criterion-met", "criterion-unmet"), function(label) {
        row <- selected[selected$label == label, ]
        if (nrow(row) != 1L) return(paste(label, "unavailable"))
        sprintf("%s %d mice / %d sessions / %d-%d trials", label, row$n_mice, row$n_sessions, row$min_count, row$max_count)
      }, character(1)), collapse = "; ")
    }
    subtraction_support <- paste("Post-omission components:", subtraction_counts("n_post_omission"),
      "Post-reward components:", subtraction_counts("n_post_reward"), sep = " ")

    heldout_average <- tables$split_inference[tables$split_inference$design == "five_fold" &
      tables$split_inference$portion == "heldout" & tables$split_inference$contrast == "average" &
      tables$split_inference$outcome %in% outcome_order, ]
    heldout_average <- heldout_average[match(outcome_order, heldout_average$outcome), ]
    reference_average <- tables$reference_inference[tables$reference_inference$contrast == "average" &
      tables$reference_inference$outcome %in% outcome_order, ]
    reference_average <- reference_average[match(outcome_order, reference_average$outcome), ]
    split_effect_text <- sprintf("Whole-session four-choice averages were %s and %s pp; five-fold held-out averages were %s and %s pp (persistence, accuracy).",
      report_format_signed(reference_average$mean_pp[1L]), report_format_signed(reference_average$mean_pp[2L]),
      report_format_signed(heldout_average$mean_pp[1L]), report_format_signed(heldout_average$mean_pp[2L]))

    lines <- c(
      "# Context switching across fitted session groups", "",
      "## Study question and cohort", "",
      sprintf("Do mice classified by a fitted reward-slope and residual rule differ in their choices after a side switch? This first-pass report covers %d mice (%s) and %d whole-session observations (%d criterion met, %d unmet), then follows with held-out and omission checks. Sessions are the analysis units within each mouse and label; inference pairs mice.",
        length(mice), paste(mice, collapse = ", "), session_total, sum(met, na.rm = TRUE), sum(unmet, na.rm = TRUE)), "",
      "## Figure 1. Trials to switch and model selection", "",
      "### 1A. Define trials to switch", "",
      "![Trial strip for the worked side switch](1A.png)", "For CT024 on June 9, Block 3 begins at trial 9. Trial 12 is the first correct choice; trial 13 is an error at post-anchor choice 1 and supplies a post-omission latency observation. Trials to switch counts choices from block entry up to, but not including, the first correct choice. The strip shows the previous and new correct sides, choices, correctness, reward, block entry, first correct choice and next choice.", "",
      "### 1B-C. Choose the session model", "",
      "![Held-out RMSE weighting comparison](rmse_weightings.png)", "![Session RMSE by model](session_rmse_by_model.png)",
      sprintf("Ten-fold held-out predictions in the same sessions had equal-session RMSE of %.3f choices for pooled M5 and %.3f for M3. The six other candidate models span %.3f choices. Their small differences support using the simpler M3 characterization without extra terms. All candidates include reward count and side; M3 shares a session-specific reward slope across sides.",
        tables$model_scores$rmse_equal_session[match("M5", tables$model_scores$model_id)],
        tables$model_scores$rmse_equal_session[match("M3", tables$model_scores$model_id)],
        diff(range(mixed_rmse, na.rm = TRUE))), "",
      "## Figure 2. Characterize independent session fits", "",
      "### 2A. Independent session fit", "", "![Worked session fit by correct side](2A.png)",
      sprintf("The June 9 session fit is tts ~ nrew + side. Both flat lines equal 1.62 choices and are drawn over each side's saved reward range. The plot summarizes %d eligible blocks at %d occupied side/reward/TTS coordinates. Block 3 is highlighted.",
        nrow(worked_blocks), nrow(occupied_fit_coordinates)), "",
      "### 2B. Choose the penalty", "", "![Paired reward slopes by penalty](2B.png)",
      sprintf("The horizontal and vertical axes are paired signed reward slopes in choices per previous rewarded trial. Of %d paired sessions, %d pass at lambda.min and %d at lambda.1se; %d %s are at (0,0). lambda.min is the CV-error minimum; lambda.1se is the strongest penalty within one standard error. Stronger shrinkage moved %d sessions inside the strict abs(B) < 0.5 cutoff, motivating lambda.min for characterization.",
        nrow(paired_slopes), sum(minimum_pass), sum(one_se_pass), zero_pairs, if (zero_pairs == 1L) "pair" else "pairs", sum(!minimum_pass & one_se_pass)), "",
      "## Figure 3. Apply and count the criterion", "",
      "### 3A. Apply the criterion", "", "![Rule features and worked sessions](3A.png)",
      paste(rule_text, "June 1 is the closest preceding unmet session; only residual IQR exceeded its cutoff. Pass requires abs(B) < 0.5, A <= 4 choices and residual IQR <= 3 choices."), "",
      "### 3B. Count the sessions", "", table_3b,
      "The unavailable-label rows are omitted. Totals are calculated from the saved per-mouse counts.", "",
      "## Figure 4A-B. Recorded task exposure", "",
      "### 4A. Session positions", "", "![Recorded session order by mouse](4A.png)",
      "Each point is one session at its recorded within-mouse position.", "",
      "### 4B. Paired within-mouse shifts", "", "![Met-minus-unmet shifts in session order](4B.png)",
      sprintf("The cohort diamond is the median shift, %+.1f positions; its bar spans the middle half, %+.1f to %+.1f. Mean paired shift is %+.2f (95%% CI %+.2f to %+.2f). Gaps limit interpretation as training exposure.",
        order_row$median_difference, order_row$q1_difference, order_row$q3_difference, order_row$mean_difference,
        order_row$ci_lower, order_row$ci_upper), "",
      "## Figure 5. Choice behavior at the two anchors", "",
      "### 5A-B. Cohort curves and paired mice", "", "![Choice outcomes by criterion group](choice_comparison_cohort.png)",
      "![Paired mouse choice differences](paired_mouse_differences.png)",
      "The fitted cohort rule defines the two groups. The shaded cohort band is plus or minus one sample SD across paired mouse values. Retention is the fraction of starting blocks still contributing. Accuracy position 0 is the first-correct-choice anchor; later denominators are blocks reaching each position. Whole-session group values weight sessions equally within mouse and label. See Figure 1A for the anchor and S1-S2 for held-out and omission checks.", "",
      "### 5C. Four-choice average differences by mouse", "", "![Mouse differences in four-choice averages](5C.png)",
      paste("Each point is one mouse's criterion-met minus criterion-unmet average over choices 1-4, in percentage points.", average_text), "",
      "### 5D. Paired inference", "", table_5d,
      "These selected contrasts are exploratory. Each outcome is a separate five-test family. The primary p-value is the paired t test with Holm adjustment; exact signed-rank p-values with Holm adjustment are secondary. Intervals are pointwise 95% t intervals.", "",
      "## Figure 6A-C. Choice latency", "",
      "### 6A-C. Latency summaries", "", "![Latency by group across endpoints](engagement_cohort_overview.png)",
      "![Paired mouse latency differences](engagement_mouse_differences.png)",
      "![Individual session median latency cloud](engagement_session_latency_cloud.png)",
      "Companion clouds: [after omission](engagement_session_latency_cloud_after_omission.png) and [after reward](engagement_session_latency_cloud_after_reward.png).",
      sprintf("Trial-start-to-unassisted-choice latency. The mean paired overall-median difference was %s (met minus unmet; pointwise 95%% t interval %s to %s); after omission %s; after reward %s; within-session omission-minus-reward %s. Positive differences indicate longer latency in criterion-met sessions. %s. Bars show each mouse/label group's session-median middle half. Excluded trials: %d uncoded and %d with no choice. Groups differ in recorded exposure and preceding-outcome mix; engagement is one possible explanation for an association.",
        report_format_ms(primary_latency$mean_difference_s), report_format_ms(primary_latency$ci_lower_s), report_format_ms(primary_latency$ci_upper_s),
        report_format_ms(omission_latency$mean_difference_s), report_format_ms(reward_latency$mean_difference_s),
        report_format_ms(subtraction_latency$mean_difference_s), paste0(subtraction_support, "."), excluded_uncoded, excluded_no_choice), "",
      latency_support_table, "",
      "## Supporting Figure S1. Shared and held-out blocks", "",
      "### S1A. Whole-session and five-fold effects", "", "![Choice effects by choice position](effect_estimates.png)",
      "### S1B. Split estimates", "", "![Whole-session reference and split estimates](S1B.png)",
      "[Behavioral curves](behavioral_curves.png)",
      paste("The whole-session reference uses its own labels. Shared and held-out blocks within each fold use the same fold labels. Scoring held-out blocks checks behavior on blocks not used to set those labels.", split_effect_text), "",
      "## Supporting Figure S2. Robustness checks", "",
      "### S2A. Omission checks", "", "![Mouse and session omission estimates](S2A.png)",
      "Each facet shows a full reference, nine leave-one-mouse estimates, and the four-early-session omission. Leave-one-mouse denominators count eight remaining mice; the four-session omission retains nine mice. The omitted sessions are CT016 April 17 and 20 and CT017 April 16 and 17.", "",
      "### S2B. Choice-4 support", "", table_s2b,
      "Cells show contributing blocks followed by distinct sessions within each label. A held-out session can appear under both labels across folds.", "",
      "## Sources", "", source_links, ""
    )
    writeLines(lines, file.path(stage, "REPORT.md"), useBytes = TRUE)

    sources <- input_manifest[c("panel_id", "input_path", "producer")]
    utils::write.csv(sources, file.path(stage, "sources.csv"), row.names = FALSE, na = "")

    scripts_dir <- file.path(stage, "scripts")
    dir.create(scripts_dir)
    scripts <- c("render_context_switch_report.R", "plot_context_switch_report_main.R",
      "plot_context_switch_report_support.R", "plot_tts_session_order.R",
      "plot_tts_session_classification.R", "context_switch_paired_inference.R",
      "run_tts_session_classification.R", "run_tts_cv.R", "tts_session_classification.R",
      "tts_cv.R", "tts_modeling.R", "source_utils.R")
    for (script in scripts) {
      if (!file.copy(file.path(report_renderer_dir, script), file.path(scripts_dir, script))) {
        stop("Could not snapshot report script: ", file.path(report_renderer_dir, script), call. = FALSE)
      }
    }
    log_lines <- c(paste("version:", report_version), paste("rendered:", format(Sys.time(), tz = "America/New_York")),
      paste("data_root:", data_root), paste("output_directory:", file.path(output_root, final_name)),
      "settings: fixed source inventory; light background; ggplot2 output 180 dpi; latency tables retain seconds",
      "inputs:", paste(paste0("  ", input_manifest$panel_id, ": ", input_manifest$input_path), collapse = "\n"),
      "warnings:", if (length(warning_messages)) paste0("  ", unique(warning_messages)) else "  none")
    writeLines(log_lines, file.path(stage, "run.log"), useBytes = TRUE)
  }, warning = function(condition) {
    warning_messages <<- c(warning_messages, conditionMessage(condition))
    invokeRestart("muffleWarning")
  })

  final_path <- file.path(output_root, final_name)
  if (!file.rename(stage, final_path)) stop("Could not publish completed report directory: ", final_path, call. = FALSE)
  normalizePath(final_path, mustWork = TRUE)
}

# Inputs: character command-line arguments in --name value pairs. Returns a
# named list containing required data-root and output-root paths.
report_parse_arguments <- function(arguments) {
  if (!length(arguments)) stop("Usage: Rscript --vanilla src/Rcode/render_context_switch_report.R --data-root PATH --output-root PATH", call. = FALSE)
  if (length(arguments) %% 2L != 0L) stop("Expected --data-root PATH and --output-root PATH.", call. = FALSE)
  values <- list()
  for (index in seq(1L, length(arguments), by = 2L)) {
    key <- gsub("-", "_", sub("^--", "", arguments[index]), fixed = TRUE)
    if (!arguments[index] %in% c("--data-root", "--output-root")) stop("Unknown argument: ", arguments[index], call. = FALSE)
    values[[key]] <- arguments[index + 1L]
  }
  if (is.null(values$data_root) || is.null(values$output_root)) {
    stop("Usage: Rscript --vanilla src/Rcode/render_context_switch_report.R --data-root PATH --output-root PATH", call. = FALSE)
  }
  values
}

if (sys.nframe() == 0L) {
  report_arguments <- report_parse_arguments(commandArgs(TRUE))
  report_path <- render_context_switch_report(report_arguments$data_root, report_arguments$output_root)
  cat(report_path, "\n", sep = "")
}
