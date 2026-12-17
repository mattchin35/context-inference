# Summarize recorded session order by the saved primary performance labels.
.session_order_file <- NULL
.session_order_frame <- NULL
for (.session_order_frame in rev(sys.frames())) {
  if (!is.null(.session_order_frame$ofile)) {
    .session_order_file <- .session_order_frame$ofile
    break
  }
}
if (is.null(.session_order_file)) {
  .session_order_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.session_order_file)) .session_order_file <- gsub("~+~", " ", .session_order_file, fixed = TRUE)
}
.session_order_file <- normalizePath(.session_order_file, mustWork = TRUE)
source(file.path(dirname(.session_order_file), "plot_tts_session_classification.R"), local = TRUE)
source(file.path(dirname(.session_order_file), "context_switch_paired_inference.R"), local = TRUE)
rm(.session_order_frame)

# Input: none. Returns the two displayed group names in left-to-right order.
session_order_performance_groups <- function() {
  c(`criterion-unmet` = "Lower performance", `criterion-met` = "Higher performance")
}

# Input: one row per mouse/session with character IDs, label and reason, Date
# session_date, and integer-valued session_order. Returns session plot rows
# and a complete mouse-by-label table of counts, median and type-7 quartiles.
# Orders are positions in the recorded roster and may be fractional in summaries.
summarize_session_order <- function(sessions) {
  keys <- c("mouse", "session")
  fields <- c(keys, "session_date", "session_order", "label", "reason")
  classification_columns(sessions, fields, "recorded session order")
  classification_ids(sessions$mouse, "mouse")
  classification_ids(sessions$session, "session")
  if (!nrow(sessions) || anyDuplicated(sessions[keys])) stop("Recorded session keys must be unique and nonempty.")
  rank <- sessions$session_order
  if (!is.numeric(rank) || any(!is.finite(rank) | rank < 1 | rank != floor(rank)) ||
      anyDuplicated(sessions[c("mouse", "session_order")])) stop("Expected unique positive integer session order within mouse.")
  if (!inherits(sessions$session_date, "Date") || anyNA(sessions$session_date)) stop("Expected a recorded Date per session.")
  display_groups <- names(session_order_performance_groups())
  labels <- c(display_groups, "unavailable")
  if (!is.character(sessions$label) || any(!sessions$label %in% labels) || !is.character(sessions$reason)) {
    stop("Expected canonical character labels and reasons.")
  }
  points <- sessions[order(sessions$mouse, rank), fields]
  rownames(points) <- NULL
  mice <- unique(points$mouse)
  offsets <- if (length(mice) > 1L) seq(-.24, .24, length.out = length(mice)) else 0
  position <- match(points$label, display_groups)
  points$cohort_x <- position + offsets[match(points$mouse, mice)]
  points$mouse_x <- position - .13

  groups <- expand.grid(label = labels, mouse = mice, stringsAsFactors = FALSE)
  for (field in c("median_order", "q1_order", "q3_order")) groups[[field]] <- NA_real_
  groups$n_sessions <- integer(nrow(groups))
  for (index in seq_len(nrow(groups))) {
    rows <- points$mouse == groups$mouse[index] & points$label == groups$label[index]
    values <- points$session_order[rows]
    groups$n_sessions[index] <- length(values)
    if (length(values) && groups$label[index] %in% display_groups) {
      quantiles <- stats::quantile(values, c(.25, .50, .75), type = 7, names = FALSE)
      groups[index, c("q1_order", "median_order", "q3_order")] <- as.list(quantiles)
    }
  }
  list(session_points = points, mouse_groups = groups)
}

# Input: mouse-by-label group counts and medians from summarize_session_order.
# Returns one row per mouse with higher-minus-lower median order, and a cohort
# row with effects in recorded positions, dimensionless paired statistics,
# historical sign p, and t and exact signed-rank results for one comparison.
compare_session_order <- function(mouse_groups) {
  classification_columns(mouse_groups, c("mouse", "label", "n_sessions", "median_order"), "session order summaries")
  if (anyDuplicated(mouse_groups[c("mouse", "label")])) stop("Duplicate mouse-group order summary.")
  mice <- sort(unique(mouse_groups$mouse))
  lower <- mouse_groups[mouse_groups$label == "criterion-unmet", ]
  higher <- mouse_groups[mouse_groups$label == "criterion-met", ]
  lower <- lower[match(mice, lower$mouse), ]
  higher <- higher[match(mice, higher$mouse), ]
  paired <- is.finite(lower$median_order) & is.finite(higher$median_order)
  shifts <- higher$median_order - lower$median_order
  mouse <- data.frame(mouse = mice, n_lower = lower$n_sessions, n_higher = higher$n_sessions,
    median_lower = lower$median_order, median_higher = higher$median_order, difference = shifts, paired = paired)
  values <- shifts[paired]
  quantiles <- stats::quantile(values, c(.25, .50, .75), type = 7, names = FALSE)
  inference <- summarize_paired_inference(values, zero_tolerance = 0)
  reason <- if (!inference$n_paired) "no_paired_mice" else if (!inference$n_effective) "all_ties" else ""
  # A one-comparison family leaves both adjusted p-values equal to raw.
  cohort <- data.frame(n_paired = inference$n_paired, n_informative = inference$n_effective,
    n_positive = inference$n_positive, n_negative = inference$n_negative, n_ties = inference$n_ties,
    median_difference = quantiles[2L], q1_difference = quantiles[1L], q3_difference = quantiles[3L],
    p_value = inference$p_sign_raw, reason = reason,
    mean_difference = inference$mean_difference, sd_difference = inference$sd_difference, ci_lower = inference$ci_lower,
    ci_upper = inference$ci_upper, d_z = inference$d_z, t_statistic = inference$t_statistic, t_df = inference$t_df,
    wilcoxon_v = inference$wilcoxon_v, n_ranked = inference$n_ranked, family_size = 1L,
    p_t_raw = inference$p_t_raw, p_t_holm = inference$p_t_raw, p_t_bonferroni = inference$p_t_raw,
    p_wilcoxon_raw = inference$p_wilcoxon_raw, p_wilcoxon_holm = inference$p_wilcoxon_raw,
    p_wilcoxon_bonferroni = inference$p_wilcoxon_raw, t_reason = inference$t_reason,
    wilcoxon_reason = inference$wilcoxon_reason)
  list(mouse_differences = mouse, cohort_comparison = cohort)
}

# Input: two numeric limits covering recorded cohort positions. Returns the
# common vertical ggplot scale, using whole-number breaks and exact positions.
session_order_axis <- function(order_limits) {
  breaks <- sort(unique(c(1L, floor(pretty(order_limits, n = 7L)))))
  ggplot2::scale_y_continuous(limits = order_limits, breaks = breaks, expand = ggplot2::expansion(add = .6))
}

# Inputs: one mouse's session points and grouped summaries plus the common
# recorded-order limits. Returns a ggplot with raw sessions, IQRs and medians.
session_order_mouse_plot <- function(points, groups, order_limits) {
  display <- session_order_performance_groups()
  shown <- points[!is.na(points$mouse_x), ]
  groups <- groups[match(names(display), groups$label), ]
  groups$summary_x <- seq_along(display) + .13
  available <- groups[groups$n_sessions > 0L, ]
  unavailable <- sum(points$label == "unavailable")
  caption <- paste("Circles show individual sessions. Diamonds and bars show each group's median and middle 50%.",
    sprintf("Sessions with an unavailable label: %d.", unavailable), sep = "\n")
  ggplot2::ggplot(shown, ggplot2::aes(mouse_x, session_order, color = label)) +
    ggplot2::geom_point(size = 2.5, alpha = .8) +
    ggplot2::geom_linerange(data = available, ggplot2::aes(summary_x, ymin = q1_order, ymax = q3_order),
      inherit.aes = FALSE, color = "#24333E", linewidth = 1.25) +
    ggplot2::geom_point(data = available, ggplot2::aes(summary_x, median_order), inherit.aes = FALSE,
      shape = 23, size = 4, stroke = .9, color = "#24333E", fill = "white") +
    ggplot2::scale_x_continuous(limits = c(.6, 2.4), breaks = seq_along(display),
      labels = sprintf("%s\nn = %d", unname(display), groups$n_sessions)) +
    session_order_axis(order_limits) + classification_color_scale() + classification_plot_theme() +
    ggplot2::theme(legend.position = "none", panel.grid.major.x = ggplot2::element_blank()) +
    ggplot2::labs(title = paste(points$mouse[1L], "session order by performance"), x = NULL,
      y = "Recorded session order", caption = caption)
}

# Inputs: all session points and the recorded-order limits. Returns the cohort
# scatter plot with deterministic mouse offsets and counts by performance group.
session_order_cohort_plot <- function(points, order_limits) {
  display <- session_order_performance_groups()
  shown <- points[!is.na(points$cohort_x), ]
  counts <- table(factor(shown$label, levels = names(display)))
  mice <- sort(unique(points$mouse))
  colors <- stats::setNames(grDevices::hcl.colors(length(mice), "Dark 3"), mice)
  ggplot2::ggplot(shown, ggplot2::aes(cohort_x, session_order, color = mouse)) +
    ggplot2::geom_point(size = 2.1, alpha = .8) +
    ggplot2::scale_color_manual(values = colors, limits = mice, drop = FALSE) +
    ggplot2::scale_x_continuous(limits = c(.6, 2.4), breaks = seq_along(display),
      labels = sprintf("%s\nn = %d", unname(display), as.integer(counts))) +
    session_order_axis(order_limits) + classification_plot_theme() +
    ggplot2::theme(panel.grid.major.x = ggplot2::element_blank()) +
    ggplot2::labs(title = "All classified sessions", x = NULL, y = "Recorded session order", color = "Mouse")
}

# Inputs: mouse differences and the single cohort row from compare_session_order.
# Returns a paired difference plot with the overall median and IQR. Its
# horizontal scale is recorded-session positions and its rows identify mice.
session_order_difference_plot <- function(mouse, cohort) {
  paired <- mouse[mouse$paired, ]
  paired$display_mouse <- factor(paired$mouse, levels = c("Cohort median", rev(mouse$mouse)))
  summary <- transform(cohort, display_mouse = factor("Cohort median", levels = levels(paired$display_mouse)))
  summary <- summary[summary$n_paired > 0L, ]
  if ("p_t_holm" %in% names(cohort)) {
    p_text <- if (is.finite(cohort$p_t_holm)) {
      sprintf("Paired t-test of the mean shift (%+.2f positions). Holm p = %s.", cohort$mean_difference,
              format.pval(cohort$p_t_holm, digits = 3L))
    } else "Paired t-test of the mean shift is unavailable."
    support <- sprintf("%d paired mice. %s", cohort$n_paired, p_text)
  } else {
    p_text <- if (is.finite(cohort$p_value)) paste("Exact sign-test p =", format.pval(cohort$p_value, digits = 3L)) else
      "Exact sign-test p unavailable"
    support <- sprintf("%d paired mice, %d with nonzero shifts. %s", cohort$n_paired, cohort$n_informative, p_text)
  }
  ggplot2::ggplot(paired, ggplot2::aes(difference, display_mouse)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
    ggplot2::geom_point(size = 2.7, color = "#246E9C") +
    ggplot2::geom_linerange(data = summary, ggplot2::aes(y = display_mouse, xmin = q1_difference, xmax = q3_difference),
      inherit.aes = FALSE, color = "#24333E", linewidth = 1.2) +
    ggplot2::geom_point(data = summary, ggplot2::aes(median_difference, display_mouse), inherit.aes = FALSE,
      shape = 23, size = 3.8, color = "#24333E", fill = "white", stroke = .9) +
    classification_plot_theme() + ggplot2::theme(panel.grid.major.y = ggplot2::element_blank()) +
    ggplot2::labs(title = "Within-mouse shifts in median session order", subtitle = support,
      x = "Higher minus lower performance (recorded-session positions)", y = NULL)
}

# Inputs: saved RDS summary and existing output directory, both path strings.
# Returns paths to the scoped PNGs after rendering only the saved values.
render_session_order_report <- function(tables_path, output_dir) {
  tables <- readRDS(tables_path)
  points <- tables$session_points
  groups <- tables$mouse_groups
  mice <- unique(points$mouse)
  figure_paths <- file.path(output_dir, paste0("session_order_", mice, ".png"))
  for (index in seq_along(mice)) {
    mouse <- mice[index]
    plot <- session_order_mouse_plot(points[points$mouse == mouse, ], groups[groups$mouse == mouse, ], tables$order_limits)
    ggplot2::ggsave(figure_paths[index], plot = plot, width = 6.8, height = 5.7, dpi = 170, bg = "white")
  }
  if (!is.null(tables$cohort_comparison)) {
    plot <- session_order_cohort_plot(points, tables$order_limits)
    shifts <- session_order_difference_plot(tables$mouse_differences, tables$cohort_comparison)
    path <- file.path(output_dir, "session_order_cohort.png")
    caption <- paste("One dot per classified session above and one difference per paired mouse below.",
      "The cohort diamond and bar show the median and middle 50% of mouse differences.",
      sprintf("Sessions with an unavailable label: %d. Order is based on the available training records.",
              sum(points$label == "unavailable")))
    write_classification_grid(list(plot, shifts), path, "Recorded session order by performance group", caption,
                              columns = 1L, panel_heights = c(1.25, 1))
    figure_paths <- c(figure_paths, path)
  }
  figure_paths
}

# Inputs: scoped report tables and archived script filenames. Returns Markdown
# lines recording session and mouse coverage, paired results and reproducibility.
session_order_summary_text <- function(tables, scripts) {
  points <- tables$session_points
  counts <- table(factor(points$label, levels = c(names(session_order_performance_groups()), "unavailable")))
  comparison <- tables$cohort_comparison
  paired_sentence <- if (!is.null(comparison) && comparison$n_paired > 0L) {
    sprintf(paste("The median higher-minus-lower shift across %d paired mice was %g recorded-session positions.",
                  "The middle 50%% ranged from %g to %g positions."), comparison$n_paired, comparison$median_difference,
            comparison$q1_difference, comparison$q3_difference)
  }
  methods <- if ("p_t_holm" %in% names(comparison)) describe_session_order_inference(comparison) else if (
    !is.null(comparison) && is.finite(comparison$p_value)
  ) {
    sprintf("The two-sided exact sign test used %d nonzero mouse differences and gave p = %.6g.",
            comparison$n_informative, comparison$p_value)
  }
  c("# Recorded session order by performance group", "",
    "Compare the timing of sessions classified under fitted_primary version 1 in the available training records.",
    sprintf("The report includes %d recorded sessions across %d mice.", nrow(points), length(unique(points$mouse))),
    sprintf("Higher performance %d, lower performance %d, unavailable %d.", counts[[2L]], counts[[1L]], counts[[3L]]),
    "Per-mouse medians and interquartile ranges use recorded session order.", paired_sentence, methods,
    "", "## Sessions", "", paste0("- ", points$session), "", "## Scripts", "", paste0("- scripts/", scripts))
}

# Input: one v2 cohort row with mean shifts, SD and interval in recorded
# positions. Returns Markdown lines separating paired inference and description.
describe_session_order_inference <- function(comparison) {
  mean_text <- if (comparison$n_paired > 0L) {
    sprintf("The mean higher-minus-lower shift across %d paired mice was %+.2f recorded-session positions.",
            comparison$n_paired, comparison$mean_difference)
  } else "No mice had both performance groups, so the mean shift is unavailable."
  primary <- if (is.finite(comparison$p_t_holm)) {
    sprintf("The two-sided paired t-test of the mean gave Holm p = %.6g with a pointwise 95%% interval from %+.2f to %+.2f recorded-session positions.",
            comparison$p_t_holm, comparison$ci_lower, comparison$ci_upper)
  } else paste0("The paired t-test and its pointwise 95% interval are unavailable (", gsub("_", " ", comparison$t_reason), ").")
  secondary <- if (is.finite(comparison$p_wilcoxon_holm)) {
    sprintf("The two-sided exact Wilcoxon signed-rank test used %d nonzero differences, with V = %g and Holm p = %.6g.",
            comparison$n_ranked, comparison$wilcoxon_v, comparison$p_wilcoxon_holm)
  } else paste0("Exact Wilcoxon signed-rank inference is unavailable (", gsub("_", " ", comparison$wilcoxon_reason), ").")
  sign <- if (is.finite(comparison$p_value)) {
    sprintf("The historical two-sided exact sign test used %d nonzero differences and gave p = %.6g in `p_value`.",
            comparison$n_informative, comparison$p_value)
  } else "The historical exact sign-test result in `p_value` is unavailable."
  c("The December 14 review used direction consistency. The primary paired t-test evaluates the mean within-mouse shift.",
    mean_text, primary, secondary,
    "The primary adjusted result is `p_t_holm`. The secondary adjusted result is `p_wilcoxon_holm`.",
    "There is one planned comparison for each method, so the raw, Holm and Bonferroni p-values agree.", sign)
}

# Input: none. Returns two-sided cohort test names, adjustment and p-column map.
session_order_inference_methods <- function() {
  list(primary = list(method = "paired t-test", alternative = "two.sided", adjustment = "holm",
                      p_raw = "p_t_raw", p_holm = "p_t_holm", p_bonferroni = "p_t_bonferroni"),
       secondary = list(method = "exact Wilcoxon signed-rank test", alternative = "two.sided",
                        p_raw = "p_wilcoxon_raw", p_holm = "p_wilcoxon_holm", p_bonferroni = "p_wilcoxon_bonferroni"),
       historical_sign = list(method = "exact sign test", alternative = "two.sided", p_raw = "p_value"))
}

# Inputs: completed classifier directory, optional mouse or full session ID,
# rule ID/version and output root (character scalars), and render (logical).
# Returns a path with numeric tables, source checksums and optional figures.
plot_tts_session_order <- function(run_dir, mouse = NULL, rule_id = "fitted_primary", rule_version = "1",
                                   session_id = NULL, output_root = NULL, render = TRUE) {
  if (!is.logical(render) || length(render) != 1L || is.na(render)) stop("render must be a logical scalar.")
  if (render && !requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required to render session-order figures.")
  run_dir <- absolute_tts_cv_path(run_dir, must_exist = TRUE)
  saved <- read_classification_report(run_dir, allow_versioned = TRUE)
  rules <- saved$metadata$rules
  if (is.null(rules)) rules <- tts_expanded_session_rules()
  rule <- select_tts_rule(rules, rule_id, rule_version)
  if (!is.null(mouse) && !is.null(session_id)) stop("Choose a mouse or one full session ID.")
  if (is.null(session_id) && identical(saved$metadata$scope$type, "session")) {
    session_id <- saved$metadata$scope$sessions$session
  }
  fields <- c("mouse", "session", "session_date", "session_order", "label", "reason")
  classification_columns(saved$sessions, fields, "saved session evidence")
  order_limits <- c(1, max(saved$sessions$session_order))
  labels <- saved$labels[saved$labels$rule_id == rule_id & saved$labels$rule_version == rule_version, ]
  scoped <- merge(saved$sessions[setdiff(fields, c("label", "reason"))],
                  labels[c("mouse", "session", "label", "reason")], by = c("mouse", "session"), sort = FALSE)
  if (nrow(scoped) != nrow(saved$sessions)) stop("Selected labels are missing scoped session owners.")
  if (!is.null(session_id)) {
    classification_ids(session_id, "session_id")
    if (length(session_id) != 1L || !session_id %in% scoped$session) stop("Unknown full session ID for this classifier.")
    scoped <- scoped[scoped$session == session_id, ]
  }
  if (!is.null(mouse)) {
    classification_ids(mouse, "mouse")
    if (length(mouse) != 1L || !mouse %in% scoped$mouse) stop("Unknown mouse for this classification run.")
    scoped <- scoped[scoped$mouse == mouse, ]
  }
  start <- proc.time()[["elapsed"]]
  tables <- summarize_session_order(scoped)
  if (is.null(mouse)) tables <- c(tables, compare_session_order(tables$mouse_groups))
  tables$order_limits <- order_limits
  if (is.null(output_root)) output_root <- file.path(run_dir, "figures", "session_order")
  report <- new_classification_directory(absolute_tts_cv_path(output_root))
  log <- file.path(report, "report.log")
  writeLines(c(paste("Started", format(Sys.time(), usetz = TRUE)), paste("Input", run_dir),
    paste("Sessions", paste(tables$session_points$session, collapse = ", "))), log)
  tryCatch({
    path <- file.path(report, "session_order_summary.rds")
    save_tts_cv_rds(tables, path)
    csv_tables <- Filter(is.data.frame, tables)
    for (name in names(csv_tables)) {
      utils::write.csv(csv_tables[[name]], file.path(report, paste0(name, ".csv")), row.names = FALSE, na = "")
    }
    if (render) render_session_order_report(path, report)
    scripts <- c(tts_cv_source_names(), "run_tts_session_classification.R", "tts_session_classification.R",
      "plot_tts_session_classification.R", "context_switch_paired_inference.R", basename(.session_order_file))
    hashes <- tts_cv_sha256(dirname(.session_order_file), scripts)
    snapshot_tts_cv_sources(report, hashes)
    metadata <- list(generator = "plot_tts_session_order", version = "2", source_run = run_dir,
      source_marker_sha256 = saved$marker_sha256, source_sha256 = hashes, rule_id = rule_id, rule_version = rule_version,
      rule = rule, scope = list(type = if (!is.null(session_id)) "session" else if (is.null(mouse)) "cohort" else "mouse",
                                sessions = tables$session_points[c("mouse", "session")]),
      units = c(order = "recorded-session position", difference = "recorded-session positions"),
      quantile_type = 7L, r_version = R.version.string,
      ggplot2_version = if (render) as.character(utils::packageVersion("ggplot2")))
    if (!is.null(tables$cohort_comparison)) {
      metadata$inference_methods <- session_order_inference_methods()
      metadata$inference_family_size <- 1L
      metadata$sign_tie_tolerance <- 0
      metadata$signed_rank_zero_tolerance <- 0
    }
    save_tts_cv_rds(metadata, file.path(report, "metadata.rds"))
    writeLines(session_order_summary_text(tables, scripts), file.path(report, "SUMMARY.md"))
    cat(sprintf("Completed in %.2f seconds\n", proc.time()[["elapsed"]] - start), file = log, append = TRUE)
    outputs <- list.files(report, recursive = TRUE)
    save_tts_cv_rds(list(metadata = metadata, output_sha256 = tts_cv_sha256(report, outputs)), file.path(report, "complete.rds"))
  }, error = function(failure) {
    cat("Report failed:", conditionMessage(failure), "\n", file = log, append = TRUE)
    stop(failure)
  })
  report
}

# Input: --run-dir PATH [--mouse ID]. Prints the absolute report directory.
main_session_order_report <- function(arguments = commandArgs(TRUE)) {
  usage <- "Usage: Rscript plot_tts_session_order.R --run-dir PATH [--mouse ID]"
  if (!length(arguments) %in% c(2L, 4L)) stop(usage, call. = FALSE)
  flags <- arguments[seq.int(1L, length(arguments), by = 2L)]
  if (!"--run-dir" %in% flags || anyDuplicated(flags) || any(!flags %in% c("--run-dir", "--mouse"))) {
    stop(usage, call. = FALSE)
  }
  values <- stats::setNames(as.list(arguments[seq.int(2L, length(arguments), by = 2L)]), flags)
  cat(plot_tts_session_order(values[["--run-dir"]], mouse = values[["--mouse"]]), "\n", sep = "")
}

if (sys.nframe() == 0L) main_session_order_report()
