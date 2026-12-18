# Plot saved context-switch choice summaries without refitting or recollecting data.

# Read a required saved table with stable column names.
# Args: run_dir existing directory and basename character(1), including extension.
# Returns data.frame with one row per saved estimate or paired difference.
read_choice_plot_table <- function(run_dir, basename) {
  path <- file.path(run_dir, basename)
  if (!file.exists(path)) stop("Missing saved choice comparison input: ", path, call. = FALSE)
  utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
}

# Verify the saved marker hashes for plot inputs when the marker contains hashes.
# Args: run_dir character(1), parsed complete marker list and relative paths.
# Returns invisible NULL; stops when a required hashed source has changed.
verify_choice_plot_inputs <- function(run_dir, marker, required) {
  if (is.null(marker$output_sha256)) return(invisible(NULL))
  digests <- marker$output_sha256
  if (!is.character(digests) || !all(required %in% names(digests))) {
    stop("complete.rds does not cover the saved plot inputs.", call. = FALSE)
  }
  if (!nzchar(Sys.which("sha256sum"))) stop("sha256sum is required to verify this run.", call. = FALSE)
  paths <- file.path(run_dir, required)
  output <- suppressWarnings(system2("sha256sum", c("--", shQuote(paths)), stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  if (!is.null(status) || length(output) != length(paths) ||
      !identical(sub("  .*?$", "", output), unname(digests[required]))) {
    stop("Saved choice comparison inputs changed after completion.", call. = FALSE)
  }
  invisible(NULL)
}

# Return validated metadata and the selected rule identity.
# Args: run_dir existing output directory. Returns metadata, marker, selected
# rule identity, and the verified v2 primary inference table when applicable.
read_choice_plot_metadata <- function(run_dir) {
  metadata_path <- file.path(run_dir, "metadata.rds")
  marker_path <- file.path(run_dir, "complete.rds")
  if (!file.exists(metadata_path) || !file.exists(marker_path)) {
    stop("A completed choice comparison run requires metadata.rds and complete.rds.", call. = FALSE)
  }
  metadata <- readRDS(metadata_path)
  marker <- readRDS(marker_path)
  if (!is.list(metadata) || !is.list(marker) || is.null(metadata$rule_id) || is.null(metadata$rule_version)) {
    stop("Choice comparison metadata or completion marker is malformed.", call. = FALSE)
  }
  has_inference <- identical(metadata$version, "context_switch_choice_comparison_v2") &&
    (identical(metadata$rule_id, "fitted_primary") || is.data.frame(metadata$rule))
  if (has_inference && is.null(marker$output_sha256)) {
    stop("complete.rds does not cover saved v2 inference.csv hashes.", call. = FALSE)
  }
  verify_choice_plot_inputs(run_dir, marker, c("metadata.rds", "mouse_estimates.rds",
    "cohort_estimates.csv", "paired_mouse_estimates.csv", if (has_inference) "inference.csv"))
  list(metadata = metadata, marker = marker, rule_id = as.character(metadata$rule_id),
       rule_version = as.character(metadata$rule_version),
       inference = if (has_inference) read_choice_plot_table(run_dir, "inference.csv"))
}

# Require the common B2 summary keys before selecting the combined-side rule.
# Args: estimate table data.frame, required column names, label character(1).
# Returns invisible NULL or stops on missing or duplicate keyed rows.
validate_choice_plot_table <- function(table, required, label) {
  if (!is.data.frame(table) || !all(required %in% names(table))) {
    stop(label, " is missing required columns: ", paste(setdiff(required, names(table)), collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Select only combined-side estimates for the rule in run metadata.
# Args: mouse estimates data.frame, cohort data.frame, paired mouse data.frame,
#   rule_id and rule_version character(1). Returns named filtered tables.
select_choice_plot_estimates <- function(mouse, cohort, paired, rule_id, rule_version) {
  keys <- c("mouse", "label", "outcome", "stratum", "position", "measure", "rule_id", "rule_version")
  validate_choice_plot_table(mouse, c(keys, "mean", "sd", "n_sessions", "blocks", "starting_blocks", "remaining_blocks"),
    "mouse_estimates.rds")
  validate_choice_plot_table(cohort, c(setdiff(keys, "mouse"), "mean", "sd", "n_mice", "mice", "n_sessions",
    "blocks", "starting_blocks", "remaining_blocks"), "cohort_estimates.csv")
  validate_choice_plot_table(paired, c("mouse", "rule_id", "rule_version", "outcome", "stratum", "position",
    "measure", "mean_met", "mean_unmet", "paired", "difference_pp"), "paired_mouse_estimates.csv")
  mouse <- mouse[mouse$rule_id == rule_id & mouse$rule_version == rule_version & mouse$stratum == "combined", , drop = FALSE]
  cohort <- cohort[cohort$rule_id == rule_id & cohort$rule_version == rule_version & cohort$stratum == "combined", , drop = FALSE]
  paired <- paired[paired$rule_id == rule_id & paired$rule_version == rule_version & paired$stratum == "combined", , drop = FALSE]
  if (!nrow(mouse) || !nrow(cohort)) stop("No combined-side estimates match the metadata rule.", call. = FALSE)
  if (anyDuplicated(mouse[keys]) || anyDuplicated(cohort[setdiff(keys, "mouse")]) ||
      anyDuplicated(paired[c("mouse", setdiff(keys, c("mouse", "label")))])) {
    stop("Choice estimate tables contain duplicate keys.", call. = FALSE)
  }
  list(mouse = mouse, cohort = cohort, paired = paired)
}

# Add aligned plotting-panel names and interval endpoints to cohort estimates.
# Args: paired cohort estimates data.frame from B2 and stratum fixed to combined.
# interval is "sd" for sample SD or "ci" for a pointwise 95% t interval across
# paired mice. Returns the same rows plus panel and interval bounds in proportions.
build_choice_cohort_plot_data <- function(cohort, interval = "sd") {
  data <- cohort
  data$panel <- ifelse(data$measure == "retention", "retention",
    ifelse(data$outcome == "switch_persistence", "persistence", "accuracy"))
  data$available <- is.finite(data$mean)
  data$lower <- data$upper <- NA_real_
  supported <- data$available & data$n_mice >= 2L & is.finite(data$sd)
  margin <- data$sd[supported]
  if (interval == "ci") {
    n <- data$n_mice[supported]
    margin <- stats::qt(.975, n - 1L) * margin / sqrt(n)
  }
  data$lower[supported] <- data$mean[supported] - margin
  data$upper[supported] <- data$mean[supported] + margin
  if (interval == "sd") {
    data$lower[supported] <- pmax(0, data$lower[supported])
    data$upper[supported] <- pmin(1, data$upper[supported])
  }
  data$label <- factor(data$label, levels = c("criterion-met", "criterion-unmet"))
  data$position <- as.integer(data$position)
  data$paired_n <- data$n_mice
  data
}

# Add a panel and session-spread interval to each mouse's saved equal-session means.
# Args: mouse data.frame from mouse_estimates.rds filtered to one mouse and rule.
# Returns rows with mean +/- one sample SD over supported sessions where n >= 2.
build_choice_mouse_plot_data <- function(mouse) {
  data <- mouse
  data$panel <- ifelse(data$measure == "retention", "retention",
    ifelse(data$outcome == "switch_persistence", "persistence", "accuracy"))
  data$available <- is.finite(data$mean) & data$n_sessions > 0L
  data$session_sd <- data$sd
  data$lower <- data$upper <- NA_real_
  ribbon <- data$available & data$n_sessions >= 2L & is.finite(data$session_sd)
  data$lower[ribbon] <- pmax(0, data$mean[ribbon] - data$session_sd[ribbon])
  data$upper[ribbon] <- pmin(1, data$mean[ribbon] + data$session_sd[ribbon])
  data$label <- factor(data$label, levels = c("criterion-met", "criterion-unmet"))
  data$position <- as.integer(data$position)
  data
}

# Apply common line, point and uncertainty styling to one probability panel.
# Args: plotting data with label/position/mean/lower/upper, panel title, x-axis,
# and interval display ("sd" ribbons or "ci" bars). Returns a ggplot on [0,1].
choice_probability_panel <- function(data, title, x_title, x_limits, breaks, interval = "sd") {
  plot_data <- choice_add_segment_ids(data)
  if (interval == "ci") {
    plot_data$position <- plot_data$position + ifelse(plot_data$label == "criterion-met", -.06, .06)
    x_limits <- x_limits + c(-.12, .12)
  }
  interval_data <- plot_data[is.finite(plot_data$lower) & is.finite(plot_data$upper), , drop = FALSE]
  line_data <- plot_data[is.finite(plot_data$mean), , drop = FALSE]
  uncertainty <- if (interval == "ci") {
    ggplot2::geom_errorbar(data = interval_data, ggplot2::aes(ymin = lower, ymax = upper),
      width = .07, linewidth = .65, show.legend = FALSE)
  } else {
    ggplot2::geom_ribbon(data = interval_data, ggplot2::aes(ymin = lower, ymax = upper, group = ribbon_segment),
      alpha = 0.18, color = NA, na.rm = TRUE)
  }
  plot <- ggplot2::ggplot(plot_data, ggplot2::aes(x = position, y = mean, color = label, fill = label)) +
    uncertainty +
    ggplot2::geom_line(data = line_data, ggplot2::aes(group = line_segment), linewidth = 0.8, na.rm = TRUE) +
    ggplot2::geom_point(data = line_data, size = 1.8, na.rm = TRUE) +
    ggplot2::scale_color_manual(values = c("criterion-met" = "#2878A5", "criterion-unmet" = "#D06B28"),
      limits = c("criterion-met", "criterion-unmet"), drop = FALSE) +
    ggplot2::scale_fill_manual(values = c("criterion-met" = "#2878A5", "criterion-unmet" = "#D06B28"),
      limits = c("criterion-met", "criterion-unmet"), drop = FALSE) +
    ggplot2::scale_x_continuous(limits = x_limits, breaks = breaks, expand = ggplot2::expansion(mult = c(0.01, 0.03))) +
    ggplot2::scale_y_continuous(limits = if (interval == "sd") c(0, 1), breaks = seq(0, 1, 0.2),
      labels = function(values) paste0(round(100 * values), "%"), expand = ggplot2::expansion(add = 0.015)) +
    ggplot2::labs(title = title, x = x_title, y = "Probability", color = NULL, fill = NULL) +
    ggplot2::theme_bw(base_size = 10) +
    ggplot2::theme(text = ggplot2::element_text(color = "black"),
      axis.text = ggplot2::element_text(color = "black", size = 8),
      plot.title = ggplot2::element_text(face = "bold", size = 11),
      legend.position = "bottom", plot.margin = ggplot2::margin(5, 8, 4, 6),
      panel.background = ggplot2::element_rect(fill = "white", color = NA),
      plot.background = ggplot2::element_rect(fill = "white", color = NA))
  if (interval == "ci") plot <- plot + ggplot2::coord_cartesian(ylim = c(0, 1))
  plot
}

# Split lines and ribbons at unsupported positions instead of bridging gaps.
# Args: plotting data with label, position, mean, lower and upper. Returns rows
# with unique line_segment/ribbon_segment IDs for each consecutive supported run.
choice_add_segment_ids <- function(data) {
  if (!nrow(data)) {
    data$line_segment <- character()
    data$ribbon_segment <- character()
    return(data)
  }
  data <- data[order(data$label, data$position), , drop = FALSE]
  data$line_segment <- data$ribbon_segment <- NA_character_
  for (label in unique(as.character(data$label))) {
    indices <- which(as.character(data$label) == label)
    indices <- indices[order(data$position[indices])]
    for (available_column in c("mean", "lower")) {
      segment <- 0L
      previous_position <- NA_real_
      segment_column <- if (available_column == "mean") "line_segment" else "ribbon_segment"
      upper_column <- if (available_column == "mean") "mean" else "upper"
      lower_column <- if (available_column == "mean") "mean" else "lower"
      for (index in indices) {
        available <- is.finite(data[[lower_column]][index]) && is.finite(data[[upper_column]][index])
        if (!available) {
          previous_position <- NA_real_
          next
        }
        if (is.na(previous_position) || data$position[index] != previous_position + 1L) segment <- segment + 1L
        data[[segment_column]][index] <- paste(label, segment, sep = "_")
        previous_position <- data$position[index]
      }
    }
  }
  data
}

# Draw aligned outcomes with the retention detail smaller under persistence.
# Args: persistence, retention and accuracy ggplots, caption and destination path.
# Returns invisible NULL after writing one light-background PNG.
write_choice_layout_png <- function(persistence, retention, accuracy, caption, path) {
  grDevices::png(path, width = 14, height = 9, units = "in", res = 160, bg = "white")
  on.exit(grDevices::dev.off(), add = TRUE)
  grid::grid.newpage()
  caption_text <- paste(strwrap(caption, width = 125), collapse = "\n")
  caption_style <- grid::gpar(fontsize = 8, lineheight = 1.05)
  text_height <- grid::convertHeight(grid::grobHeight(grid::textGrob(caption_text, gp = caption_style)), "in", valueOnly = TRUE)
  caption_height <- max(0.58, text_height + 0.15)
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(4L, 2L,
    heights = grid::unit(c(0.28, 1.5, 0.52, caption_height), c("in", "null", "null", "in")))))
  grid::grid.text("Conditional choice outcomes by criterion group",
    vp = grid::viewport(layout.pos.row = 1L, layout.pos.col = 1:2),
    gp = grid::gpar(fontsize = 14, fontface = "bold"))
  print(persistence, vp = grid::viewport(layout.pos.row = 2L, layout.pos.col = 1L))
  print(accuracy, vp = grid::viewport(layout.pos.row = 2L, layout.pos.col = 2L))
  print(retention, vp = grid::viewport(layout.pos.row = 3L, layout.pos.col = 1L))
  caption_view <- grid::viewport(layout.pos.row = 4L, layout.pos.col = 1:2,
    x = grid::unit(0, "npc"), y = grid::unit(1, "npc"), width = grid::unit(1, "npc"), height = grid::unit(1, "npc"),
    just = c("left", "top"), clip = "on")
  grid::grid.text(caption_text,
    x = grid::unit(0.015, "npc"), y = grid::unit(0.97, "npc"), just = c("left", "top"),
    vp = caption_view, gp = caption_style)
  invisible(NULL)
}

# Add group support counts and units to the cohort figure caption.
# Args: metadata list with rule and membership fields and optional verified
# inference data.frame (with average differences in percentage points), and
# interval display ("sd" or "ci").
# Returns character(1) caption describing rule, groups and source support.
choice_cohort_caption <- function(metadata, inference = NULL, interval = "sd") {
  membership <- metadata$membership
  if (is.null(membership)) membership <- metadata$membership_counts
  membership_text <- if (is.null(membership)) "Membership counts are recorded in metadata." else
    paste(paste(names(membership), as.integer(membership), sep = " "), collapse = "; ")
  definition <- if (is.null(metadata$rule_definition)) "" else metadata$rule_definition
  variation <- if (interval == "ci") {
    "Each curve averages paired mice at that position. Bars show pointwise 95% t intervals for each group mean when at least two mice contribute."
  } else {
    "Each curve averages paired mice at that position; shading is plus or minus one sample SD across mice when at least two contribute."
  }
  caption <- sprintf("Rule %s version %s. %s Membership %s. Labels and conditional persistence share first-correct evidence. %s Accuracy position 0 is the first correct choice.",
                     metadata$rule_id, metadata$rule_version, definition, membership_text, variation)
  scope_type <- if (is.list(metadata$scope)) metadata$scope$type else metadata$scope
  if (is.null(inference) || !identical(metadata$version, "context_switch_choice_comparison_v2") ||
      !(identical(metadata$rule_id, "fitted_primary") || is.data.frame(metadata$rule)) ||
      !identical(scope_type, "cohort")) return(caption)
  validate_choice_plot_table(inference, c("rule_id", "rule_version", "outcome", "contrast", "n_paired", "mean_pp", "p_t_holm"),
                             "inference.csv")
  average <- inference[inference$contrast %in% "average" & inference$rule_id %in% metadata$rule_id &
                         as.character(inference$rule_version) %in% as.character(metadata$rule_version), , drop = FALSE]
  outcomes <- c(switch_persistence = "Persistence", post_first_correct_accuracy = "Accuracy")
  if (nrow(average) != length(outcomes) || !setequal(average$outcome, names(outcomes))) {
    stop("Expected one saved average inference row for each choice outcome.", call. = FALSE)
  }
  average <- average[match(names(outcomes), average$outcome), , drop = FALSE]
  texts <- character(nrow(average))
  for (index in seq_len(nrow(average))) {
    row <- average[index, , drop = FALSE]
    p_value <- if (is.finite(row$p_t_holm)) format.pval(row$p_t_holm, digits = 3) else "unavailable"
    effect <- if (is.finite(row$mean_pp)) sprintf("%+.2f percentage points", row$mean_pp) else "unavailable effect"
    texts[index] <- sprintf("%s %s (%d paired mice, Holm p %s)", outcomes[[row$outcome]], effect, row$n_paired, p_value)
  }
  paste(caption, "Four-choice averages use the paired t-test with Holm adjustment.", paste0(paste(texts, collapse = ". "), "."))
}

# Summarize the paired mouse denominator at every position for panel subtitles.
# Args: panel data.frame with position and n_mice. Returns character(1) compact count list.
choice_paired_support_subtitle <- function(data) {
  counts <- unique(data[c("position", "n_mice")])
  counts <- counts[order(counts$position), , drop = FALSE]
  if (!nrow(counts)) return("No paired mouse estimates")
  paste0("Paired mice by choice: ", paste0(counts$position, "=", counts$n_mice, collapse = ", "))
}

# Create the cross-mouse cohort PNG and the source table used to draw it.
# Args: estimates list(mouse/cohort/paired), metadata, figure path and optional
# verified inference data.frame, and interval display. Returns plot data keyed
# by outcome, group and choice position, with bounds in proportions.
write_choice_cohort_figure <- function(tables, metadata, figure_dir, inference = NULL, interval = "sd") {
  plot_data <- build_choice_cohort_plot_data(tables$cohort, interval)
  stem <- if (interval == "ci") "choice_comparison_cohort_ci" else "choice_comparison_cohort"
  utils::write.csv(plot_data, file.path(figure_dir, paste0(stem, "_source.csv")),
    row.names = FALSE, na = "")
  persistence <- plot_data[plot_data$panel == "persistence" & plot_data$measure == "choice_probability", ]
  retention <- plot_data[plot_data$panel == "retention" & plot_data$measure == "retention", ]
  accuracy <- plot_data[plot_data$panel == "accuracy" & plot_data$measure == "choice_probability", ]
  persistence_plot <- choice_probability_panel(persistence, "Conditional switch persistence", "Choice after switch",
    c(1, 4), 1:4, interval) +
    ggplot2::labs(subtitle = choice_paired_support_subtitle(persistence))
  retention_plot <- choice_probability_panel(retention, "Retention", "Choice after switch", c(1, 4), 1:4, interval) +
    ggplot2::labs(subtitle = choice_paired_support_subtitle(retention)) +
    ggplot2::theme(legend.position = "none", plot.title = ggplot2::element_text(size = 10))
  accuracy_plot <- choice_probability_panel(accuracy, "Post-first-correct accuracy", "Choice after first correct",
    c(0, 4), 0:4, interval) +
    ggplot2::labs(subtitle = choice_paired_support_subtitle(accuracy))
  caption <- choice_cohort_caption(metadata, inference, interval)
  path <- file.path(figure_dir, paste0(stem, ".png"))
  write_choice_layout_png(persistence_plot, retention_plot, accuracy_plot, caption, path)
  invisible(plot_data)
}

# Create one within-mouse figure, retaining one-sided support and session SD.
# Args: one-mouse estimate table and metadata list. Returns plotting data with
# `session_sd` from B2 `sd`, support columns and source-compatible panel labels.
write_choice_mouse_figure <- function(mouse, metadata, figure_dir) {
  mouse_id <- unique(mouse$mouse)
  if (length(mouse_id) != 1L) stop("A mouse figure requires exactly one mouse.", call. = FALSE)
  plot_data <- build_choice_mouse_plot_data(mouse)
  source_name <- paste0("choice_comparison_", mouse_id, "_source.csv")
  utils::write.csv(plot_data, file.path(figure_dir, source_name), row.names = FALSE, na = "")
  persistence <- plot_data[plot_data$panel == "persistence" & plot_data$measure == "choice_probability", ]
  retention <- plot_data[plot_data$panel == "retention" & plot_data$measure == "retention", ]
  accuracy <- plot_data[plot_data$panel == "accuracy" & plot_data$measure == "choice_probability", ]
  persistence_plot <- choice_probability_panel(persistence, "Conditional switch persistence", "Choice after switch", c(1, 4), 1:4)
  retention_plot <- choice_probability_panel(retention, "Retention", "Choice after switch", c(1, 4), 1:4) +
    ggplot2::theme(legend.position = "none", plot.title = ggplot2::element_text(size = 10))
  accuracy_plot <- choice_probability_panel(accuracy, "Post-first-correct accuracy", "Choice after first correct", c(0, 4), 0:4)
  definition <- if (is.null(metadata$rule_definition)) "" else metadata$rule_definition
  caption <- sprintf("Mouse %s. Rule %s version %s. %s The label and conditional persistence share first-correct events. Lines are equal-weight means of contributing session proportions. Shading is plus or minus one sample SD across sessions when at least two contribute; a lone session is shown as a point. Missing group support remains a gap.",
    mouse_id, metadata$rule_id, metadata$rule_version, definition)
  path <- file.path(figure_dir, paste0("choice_comparison_", mouse_id, ".png"))
  write_choice_layout_png(persistence_plot, retention_plot, accuracy_plot, caption, path)
  invisible(plot_data)
}

# Save the mouse-level paired difference companion and its exact source rows.
# Args: paired mouse data.frame and rule metadata. Returns filtered source table.
write_choice_difference_figure <- function(paired, metadata, figure_dir) {
  data <- paired[paired$rule_id == metadata$rule_id & paired$rule_version == metadata$rule_version &
    paired$stratum == "combined" & paired$paired %in% TRUE, , drop = FALSE]
  data$panel <- ifelse(data$measure == "retention", "retention",
    ifelse(data$outcome == "switch_persistence", "persistence", "accuracy"))
  utils::write.csv(data, file.path(figure_dir, "paired_mouse_differences_source.csv"), row.names = FALSE, na = "")
  if (!nrow(data)) {
    plot <- ggplot2::ggplot() + ggplot2::annotate("text", x = 0, y = 0,
      label = "No paired mouse estimates for this rule.", size = 5) +
      ggplot2::labs(title = "Paired mouse differences", x = NULL, y = NULL) +
      ggplot2::theme_bw(base_size = 12) + ggplot2::theme(
        axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
        panel.grid = ggplot2::element_blank(),
        text = ggplot2::element_text(color = "black"),
        plot.background = ggplot2::element_rect(fill = "white", color = NA),
        panel.background = ggplot2::element_rect(fill = "white", color = NA))
    ggplot2::ggsave(file.path(figure_dir, "paired_mouse_differences.png"), plot = plot,
      width = 12, height = 4, units = "in", dpi = 160, bg = "white")
    return(invisible(data))
  }
  plot_data <- data[data$measure %in% c("choice_probability", "retention"), , drop = FALSE]
  plot_data$panel <- factor(plot_data$panel, levels = c("persistence", "retention", "accuracy"),
    labels = c("Conditional switch persistence", "Retention", "Post-first-correct accuracy"))
  plot <- ggplot2::ggplot(plot_data, ggplot2::aes(x = position, y = difference_pp,
    color = mouse, group = mouse)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray45", linetype = "dashed") +
    ggplot2::geom_line(na.rm = TRUE, linewidth = 0.7) + ggplot2::geom_point(na.rm = TRUE, size = 1.5) +
    ggplot2::facet_wrap(~ panel, nrow = 1L, scales = "free_x") +
    ggplot2::scale_x_continuous(breaks = 0:4) +
    ggplot2::labs(title = "Paired mouse differences", subtitle = "Criterion-met minus criterion-unmet",
      x = "Choice position", y = "Difference (percentage points)", color = "Mouse") +
    ggplot2::theme_bw(base_size = 10) + ggplot2::theme(
      text = ggplot2::element_text(color = "black"), axis.text = ggplot2::element_text(color = "black", size = 8),
      plot.title = ggplot2::element_text(face = "bold", size = 12), legend.position = "bottom",
      panel.background = ggplot2::element_rect(fill = "white", color = NA),
      plot.background = ggplot2::element_rect(fill = "white", color = NA))
  ggplot2::ggsave(file.path(figure_dir, "paired_mouse_differences.png"), plot = plot,
    width = 12, height = 5, units = "in", dpi = 160, bg = "white")
  invisible(data)
}

# Render the saved comparison into its existing figures directory.
# Args: run_dir character(1) completed B2 comparison directory with metadata.rds,
#   complete.rds, mouse_estimates.rds, cohort_estimates.csv, and
#   paired_mouse_estimates.csv. Values are proportions except difference_pp,
#   which is percentage points; positions are choice indices. Returns absolute
#   report directory containing PNGs and matching source CSVs. An optional
#   figure_dir overrides the destination; include_mouse enables mouse curves.
plot_context_switch_choice_comparison <- function(run_dir, figure_dir = NULL, include_mouse = TRUE) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required for choice comparison plots.", call. = FALSE)
  if (!is.character(run_dir) || length(run_dir) != 1L || is.na(run_dir) || !nzchar(run_dir) || !dir.exists(run_dir)) {
    stop("run_dir must be an existing directory path.", call. = FALSE)
  }
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  completed <- read_choice_plot_metadata(run_dir)
  metadata <- completed$metadata
  mouse <- readRDS(file.path(run_dir, "mouse_estimates.rds"))
  cohort <- read_choice_plot_table(run_dir, "cohort_estimates.csv")
  paired <- read_choice_plot_table(run_dir, "paired_mouse_estimates.csv")
  tables <- select_choice_plot_estimates(mouse, cohort, paired, completed$rule_id, completed$rule_version)
  if (is.null(figure_dir)) figure_dir <- file.path(run_dir, "figures")
  if (!dir.exists(figure_dir) && !dir.create(figure_dir, recursive = TRUE)) stop("Could not create figures directory.", call. = FALSE)
  write_choice_cohort_figure(tables, metadata, figure_dir, completed$inference)
  if (any(tables$cohort$n_mice > 0L)) {
    write_choice_cohort_figure(tables, metadata, figure_dir, completed$inference, interval = "ci")
  }
  for (mouse_id in if (include_mouse) unique(tables$mouse$mouse) else character()) {
    write_choice_mouse_figure(tables$mouse[tables$mouse$mouse == mouse_id, , drop = FALSE], metadata, figure_dir)
  }
  write_choice_difference_figure(tables$paired, metadata, figure_dir)
  normalizePath(figure_dir, mustWork = TRUE)
}

# CLI for a saved B2 comparison directory.
# Args: --run-dir PATH. Returns the absolute figures directory, printed to stdout.
main_context_switch_choice_plot <- function() {
  arguments <- commandArgs(TRUE)
  if (length(arguments) != 2L || arguments[1L] != "--run-dir") {
    stop("Usage: Rscript plot_context_switch_choice_comparison.R --run-dir PATH", call. = FALSE)
  }
  output <- plot_context_switch_choice_comparison(arguments[2L])
  cat(output, "\n")
  invisible(output)
}

if (sys.nframe() == 0L) main_context_switch_choice_plot()
