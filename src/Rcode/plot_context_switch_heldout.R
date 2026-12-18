# Render held-out context-switch reviews from completed saved results only.

# Inputs are file paths. Returns named SHA-256 strings or stops on read failure.
heldout_plot_hash <- function(paths) {
  if (!length(paths) || any(!file.exists(paths)) || !nzchar(Sys.which("sha256sum"))) {
    stop("Cannot verify held-out report input hashes.", call. = FALSE)
  }
  output <- system2("sha256sum", c("--", shQuote(paths)), stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(output, "status")) || length(output) != length(paths)) {
    stop("Cannot verify held-out report input hashes.", call. = FALSE)
  }
  stats::setNames(substr(output, 1L, 64L), paths)
}

# Input is a completed run directory. Returns verified metadata and tables.
read_heldout_plot_run <- function(run_dir) {
  marker <- readRDS(file.path(run_dir, "complete.rds"))
  files <- c("metadata.rds", "tables.rds")
  if (!is.character(marker$output_sha256) || !all(files %in% names(marker$output_sha256)) ||
      !identical(unname(heldout_plot_hash(file.path(run_dir, files))), unname(marker$output_sha256[files]))) {
    stop("Held-out report input integrity check failed.", call. = FALSE)
  }
  metadata <- readRDS(file.path(run_dir, "metadata.rds"))
  tables <- readRDS(file.path(run_dir, "tables.rds"))
  if (!metadata$scope$type %in% c("session", "cohort")) stop("Unknown held-out scope.", call. = FALSE)
  list(metadata = metadata, tables = tables)
}

# Input is a session index row with a saved path and digest. Returns its
# verified result list. No live data or fit code is needed.
read_heldout_plot_session <- function(index) {
  actual <- heldout_plot_hash(index$result_path)
  if (!identical(unname(actual), as.character(index$result_sha256))) {
    stop("Held-out session result hash integrity check failed.", call. = FALSE)
  }
  readRDS(index$result_path)
}

# Inputs are saved cohort estimates and a comparison identifier. Returns
# combined-side probability and retention rows, with SD bounds in proportions.
heldout_curve_rows <- function(data, comparison) {
  data <- data[data$stratum == "combined", , drop = FALSE]
  data$comparison <- comparison
  data$panel <- ifelse(data$measure == "retention", "retention",
    ifelse(data$outcome == "switch_persistence", "persistence", "accuracy"))
  data$lower <- data$upper <- NA_real_
  supported <- is.finite(data$mean) & data$n_mice >= 2L & is.finite(data$sd)
  data$lower[supported] <- pmax(0, data$mean[supported] - data$sd[supported])
  data$upper[supported] <- pmin(1, data$mean[supported] + data$sd[supported])
  data
}

# Input is one panel of probability rows. Returns a ggplot with gaps at
# unsupported positions. Ribbons require two contributing mice.
heldout_probability_plot <- function(data, title, y_label, accuracy = FALSE) {
  data <- data[order(data$label, data$position), , drop = FALSE]
  data$line_group <- data$ribbon_group <- NA_character_
  for (label in unique(data$label)) {
    rows <- which(data$label == label)
    for (field in c("mean", "lower")) {
      present <- is.finite(data[[field]][rows])
      segment <- cumsum(!present | c(TRUE, diff(data$position[rows]) != 1L))
      column <- if (field == "mean") "line_group" else "ribbon_group"
      data[[column]][rows[present]] <- paste(label, segment[present])
    }
  }
  ribbon <- data[is.finite(data$lower) & is.finite(data$upper), , drop = FALSE]
  line <- data[is.finite(data$mean), , drop = FALSE]
  colors <- c("criterion-met" = "#2878A5", "criterion-unmet" = "#D06B28")
  ggplot2::ggplot(data, ggplot2::aes(x = position, y = mean, color = label, fill = label)) +
    ggplot2::geom_ribbon(data = ribbon, ggplot2::aes(ymin = lower, ymax = upper, group = ribbon_group),
                         color = NA, alpha = 0.18, na.rm = TRUE) +
    ggplot2::geom_line(data = line, ggplot2::aes(group = line_group), linewidth = 0.8, na.rm = TRUE) +
    ggplot2::geom_point(data = line, size = 1.8, na.rm = TRUE) +
    ggplot2::scale_color_manual(values = colors, drop = FALSE) +
    ggplot2::scale_fill_manual(values = colors, drop = FALSE) +
    ggplot2::scale_x_continuous(breaks = if (accuracy) 0:4 else 1:4,
                               limits = if (accuracy) c(0, 4) else c(1, 4)) +
    ggplot2::scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25),
                               expand = ggplot2::expansion(add = 0.015)) +
    ggplot2::labs(title = title, x = "Choice", y = y_label) +
    ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(legend.position = "none", plot.title = ggplot2::element_text(face = "bold", size = 12),
                   plot.margin = ggplot2::margin(5, 9, 5, 5))
}

# Inputs are a PNG path, grid dimensions and a drawing function. Writes an
# opaque PNG of the given size in inches and closes the device on error.
heldout_draw_png <- function(path, width, height, draw) {
  grDevices::png(path, width = width, height = height, units = "in", res = 120, bg = "white")
  on.exit(grDevices::dev.off())
  grid::grid.newpage()
  draw()
}

# Inputs are a grid row, column and ggplot. Draws the plot into the current
# layout viewport and returns invisibly.
heldout_grid_plot <- function(plot, row, column) {
  print(plot, vp = grid::viewport(layout.pos.row = row, layout.pos.col = column), newpage = FALSE)
}

# Inputs are normalized cohort curve rows and an output PNG path. Draws the
# aligned three comparisons with a shared legend and caption.
draw_heldout_curves <- function(data, path) {
  comparisons <- c("whole_session", "five_fold_shared", "five_fold_heldout")
  titles <- c("Whole session", "Five-fold shared blocks", "Five-fold held-out blocks")
  panels <- c("persistence", "retention", "accuracy")
  labels <- c("Previous-side choice after a switch", "Blocks still contributing", "Accuracy after the first correct choice")
  heldout_draw_png(path, 16, 11, function() {
    grid::grid.text("Choice behavior by classification", y = 0.975,
                    gp = grid::gpar(fontsize = 19, fontface = "bold"))
    grid::grid.text("Criterion met", x = 0.44, y = 0.94, gp = grid::gpar(col = "#2878A5", fontsize = 13))
    grid::grid.text("Criterion unmet", x = 0.57, y = 0.94, gp = grid::gpar(col = "#D06B28", fontsize = 13))
    grid::pushViewport(grid::viewport(y = 0.49, height = 0.86,
      layout = grid::grid.layout(3, 3)))
    for (column in seq_along(comparisons)) for (row in seq_along(panels)) {
      selected <- data[data$comparison == comparisons[column] & data$panel == panels[row], , drop = FALSE]
      heldout_grid_plot(heldout_probability_plot(selected, if (row == 1L) titles[column] else "",
        if (column == 1L) labels[row] else "Proportion", row == 3L), row, column)
    }
    grid::popViewport()
    grid::grid.text("Shading shows one sample SD across paired mice where at least two contribute. Choice 0 is a descriptive accuracy anchor.",
                    y = 0.025, gp = grid::gpar(fontsize = 11))
  })
}

# Inputs are a single outcome/comparison inference table and a title. Returns
# a ggplot of met minus unmet in pp with pointwise 95% t intervals and n.
heldout_effect_plot <- function(data, title, y_label) {
  contrasts <- c(paste0("choice_", 1:4), "average")
  data <- data[match(contrasts, data$contrast), , drop = FALSE]
  data$x <- seq_along(contrasts)
  labels <- paste0(c("1", "2", "3", "4", "Mean"), "\nn=", data$n_paired)
  valid <- data[is.finite(data$mean_pp), , drop = FALSE]
  intervals <- valid[is.finite(valid$ci_lower_pp) & is.finite(valid$ci_upper_pp), , drop = FALSE]
  ggplot2::ggplot(data, ggplot2::aes(x = x, y = mean_pp)) +
    ggplot2::geom_hline(yintercept = 0, color = "grey55", linetype = "dashed") +
    ggplot2::geom_errorbar(data = intervals, ggplot2::aes(ymin = ci_lower_pp, ymax = ci_upper_pp),
                           width = 0.16, color = "#2878A5") +
    ggplot2::geom_point(data = valid, size = 2.5, color = "#2878A5") +
    ggplot2::geom_text(data = data[!is.finite(data$mean_pp), , drop = FALSE],
                       ggplot2::aes(y = 0, label = "NA"), color = "grey40", size = 3) +
    ggplot2::scale_x_continuous(breaks = 1:5, labels = labels) +
    ggplot2::labs(title = title, x = "Choice and paired mice", y = y_label) +
    ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold", size = 12))
}

# Inputs are three comparison inference rows and a PNG path. Draws effects
# with a common vertical range across panels.
draw_heldout_effects <- function(data, path) {
  comparisons <- c("whole_session", "five_fold_shared", "five_fold_heldout")
  titles <- c("Whole session", "Five-fold shared blocks", "Five-fold held-out blocks")
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  labels <- c("Previous-side choice\nDifference (pp)", "Accuracy\nDifference (pp)")
  limits <- range(c(0, data$mean_pp, data$ci_lower_pp, data$ci_upper_pp), finite = TRUE)
  padding <- max(diff(limits) * 0.08, 1)
  averages <- data[data$comparison == "five_fold_heldout" & data$contrast == "average", ]
  outcome_labels <- c(switch_persistence = "Previous-side choice", post_first_correct_accuracy = "Accuracy")
  result <- ifelse(is.finite(averages$mean_pp),
    sprintf("%+.2f pp (Holm p %s)", averages$mean_pp,
      ifelse(is.finite(averages$p_t_holm), format.pval(averages$p_t_holm, digits = 3L), "unavailable")),
    "unavailable")
  primary <- paste("Five-fold held-out four-choice averages.",
                   paste(paste(outcome_labels[averages$outcome], result), collapse = "   "))
  heldout_draw_png(path, 16, 8, function() {
    grid::grid.text("Paired choice differences by criterion group", y = 0.965,
                    gp = grid::gpar(fontsize = 19, fontface = "bold"))
    grid::pushViewport(grid::viewport(y = 0.51, height = 0.80, layout = grid::grid.layout(2, 3)))
    for (column in seq_along(comparisons)) for (row in seq_along(outcomes)) {
      selected <- data[data$comparison == comparisons[column] & data$outcome == outcomes[row], , drop = FALSE]
      plot <- heldout_effect_plot(selected, if (row == 1L) titles[column] else "", labels[row]) +
        ggplot2::coord_cartesian(ylim = limits + c(-padding, padding))
      heldout_grid_plot(plot, row, column)
    }
    grid::popViewport()
    grid::grid.text("Met minus unmet in percentage points. Bars show pointwise 95% t intervals. Split averages use complete four-choice folds. Paired t with Holm is primary.",
                    y = 0.055, gp = grid::gpar(fontsize = 10))
    grid::grid.text(primary, y = 0.029, gp = grid::gpar(fontsize = 10))
  })
}

# Inputs are five-fold held-out cohort tables and one mouse ID. Returns plot
# inputs with group means in proportions and paired differences in pp.
heldout_mouse_plot_data <- function(split, mouse) {
  choose_mouse <- function(data) {
    data[data$design == "five_fold" & data$portion == "heldout" & data$mouse == mouse, , drop = FALSE]
  }
  curves <- choose_mouse(split$mouse_estimates)
  curves$n_mice <- as.integer(is.finite(curves$mean))
  curves$sd <- NA_real_
  list(curves = heldout_curve_rows(curves, "five_fold_heldout"), differences = choose_mouse(split$mouse_differences))
}

# Input is one mouse's saved differences in percentage points. Returns the
# choice and average panels with their fold support placed above the points.
heldout_mouse_difference_plot <- function(differences) {
  differences <- differences[differences$measure == "choice_probability" &
    differences$contrast %in% c(paste0("choice_", 1:4), "average"), ]
  differences$choice <- factor(differences$contrast, levels = c(paste0("choice_", 1:4), "average"),
                               labels = c("1", "2", "3", "4", "Mean"))
  differences$panel <- ifelse(differences$outcome == "switch_persistence", "Previous-side choice", "Accuracy")
  differences$support_text <- paste0(differences$n_paired_folds, "/5")
  ggplot2::ggplot(differences, ggplot2::aes(x = choice, y = difference_pp)) +
    ggplot2::geom_hline(yintercept = 0, color = "grey55", linetype = "dashed") +
    ggplot2::geom_point(color = "#2878A5", size = 2.5, na.rm = TRUE) +
    ggplot2::geom_text(ggplot2::aes(y = Inf, label = support_text), vjust = 1.3, color = "grey35", size = 3) +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0.05, 0.16))) +
    ggplot2::facet_wrap(~ panel) + ggplot2::labs(x = "Choice", y = "Met minus unmet (pp)") +
    ggplot2::theme_bw(base_size = 12)
}

# Inputs are one mouse's normalized curve and difference tables and a PNG
# destination. Draws proportions and paired differences with fold support.
draw_heldout_mouse <- function(data, mouse, path) {
  panels <- c("persistence", "retention", "accuracy")
  titles <- c("Previous-side choice after a switch", "Blocks still contributing", "Accuracy after the first correct choice")
  plot <- heldout_mouse_difference_plot(data$differences)
  heldout_draw_png(path, 13, 8, function() {
    grid::grid.text(paste(mouse, "five-fold held-out choices"), y = 0.965,
                    gp = grid::gpar(fontsize = 17, fontface = "bold"))
    grid::grid.text("Criterion met", x = 0.43, y = 0.92, gp = grid::gpar(col = "#2878A5", fontsize = 11))
    grid::grid.text("Criterion unmet", x = 0.57, y = 0.92, gp = grid::gpar(col = "#D06B28", fontsize = 11))
    grid::pushViewport(grid::viewport(y = 0.48, height = 0.82, layout = grid::grid.layout(2, 3)))
    for (i in seq_along(panels)) {
      rows <- data$curves[data$curves$panel == panels[i], ]
      heldout_grid_plot(heldout_probability_plot(rows, titles[i], "Proportion", i == 3L), 1L, i)
    }
    heldout_grid_plot(plot, 2L, 1:3)
    grid::popViewport()
    grid::grid.text("Numbers at the top of each panel show paired folds. The source table gives distinct contributing sessions for both groups.",
                    y = 0.025, gp = grid::gpar(fontsize = 10))
  })
}

# Inputs are saved pilot session data and the diagnostic PNG destination.
# Draws original-block assignment and held-out choice-4 support in blocks.
draw_heldout_pilot <- function(session, path) {
  assignments <- session$assignments
  labels <- session$split_labels
  key <- function(rows) paste(rows$design, rows$fold)
  design_titles <- c(five_fold = "Five-fold", ten_fold = "Ten-fold", chronological = "Chronological")
  short_label <- c("criterion-met" = "Met", "criterion-unmet" = "Unmet", unavailable = "Unavailable")
  names <- sprintf("%s %s  |  %s  |  %d fit rows", design_titles[labels$design], labels$fold,
                   short_label[labels$label], labels$n_fit)
  assignments$split <- factor(names[match(key(assignments), key(labels))], levels = rev(names))
  assignments$role <- ifelse(assignments$portion == "heldout", "Held out",
    ifelse(assignments$fit_eligible, "Shared, fitted", "Shared, excluded from fit"))
  palette <- c("Shared, fitted" = "#d6e5ef", "Shared, excluded from fit" = "#b2b6ba", "Held out" = "#c96324")
  map <- ggplot2::ggplot(assignments, ggplot2::aes(x = block_ix, y = split, fill = role)) +
    ggplot2::geom_tile(width = 0.94, height = 0.83) + ggplot2::scale_fill_manual(values = palette, name = NULL) +
    ggplot2::labs(title = "Original block assignment and criterion label", x = "Original block index", y = NULL) +
    ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(legend.position = "bottom", panel.grid = ggplot2::element_blank())
  counts <- session$choice_counts
  counts <- counts[counts$position == 4L & counts$portion == "heldout" & counts$stratum == "combined", ]
  counts$split <- factor(names[match(key(counts), key(labels))], levels = rev(names))
  counts$metric <- ifelse(counts$outcome == "switch_persistence", "Previous-side choice", "Accuracy")
  support <- ggplot2::ggplot(counts, ggplot2::aes(x = blocks, y = split, color = metric)) +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = 0.65), size = 2.0) +
    ggplot2::scale_x_continuous(breaks = function(limits) pretty(limits, n = 4)) +
    ggplot2::scale_color_manual(values = c("Previous-side choice" = "#2878A5", "Accuracy" = "#c96324"), name = NULL) +
    ggplot2::labs(title = "Held-out blocks reaching choice 4", x = "Blocks", y = NULL) +
    ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(legend.position = "bottom", axis.text.y = ggplot2::element_blank(),
                   axis.ticks.y = ggplot2::element_blank())
  heldout_draw_png(path, 15, 9, function() {
    grid::grid.text(paste(labels$session[1L], "held-out pilot"), y = 0.963,
                    gp = grid::gpar(fontsize = 18, fontface = "bold"))
    grid::pushViewport(grid::viewport(y = 0.49, height = 0.85,
      layout = grid::grid.layout(1L, 2L, widths = grid::unit(c(3.0, 1), "null"))))
    heldout_grid_plot(map, 1L, 1L)
    heldout_grid_plot(support, 1L, 2L)
    grid::popViewport()
    grid::grid.text("Each split uses one label for both portions. Zero blocks means the choice probability is unavailable.",
                    y = 0.03, gp = grid::gpar(fontsize = 11))
  })
}

# Inputs are a completed run and its verified saved data. Writes descriptive
# figures and source tables and returns the directory path. The default writes
# a dated directory; figure_dir may specify an existing report directory.
plot_context_switch_heldout <- function(run_dir, figure_dir = NULL, include_mouse = TRUE) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required to render the held-out report.")
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  saved <- read_heldout_plot_run(run_dir)
  tables <- saved$tables
  pilot <- saved$metadata$scope$type == "session"
  if (pilot) {
    if (nrow(tables$session_index) != 1L) stop("The pilot must contain exactly one session.")
    session <- read_heldout_plot_session(tables$session_index)
  }
  report <- figure_dir
  if (is.null(report)) {
    parent <- file.path(run_dir, "figures")
    dir.create(parent, recursive = TRUE, showWarnings = FALSE)
    stem <- paste0("heldout_figures_", format(Sys.time(), "%Y-%m-%d_%H%M%S"))
    for (suffix in 0:999) {
      candidate <- file.path(parent, paste0(stem, if (suffix) sprintf("_%03d", suffix) else ""))
      if (dir.create(candidate, showWarnings = FALSE)) {
        report <- candidate
        break
      }
    }
  } else dir.create(report, recursive = TRUE, showWarnings = FALSE)
  if (is.null(report)) stop("Could not create a dated held-out figure directory.")
  if (pilot) {
    draw_heldout_pilot(session, file.path(report, "pilot_split_counts.png"))
    write_heldout_figure_tables(report, list(pilot_split_counts_source = session$choice_counts,
      pilot_split_labels_source = session$split_labels, pilot_block_assignments_source = session$assignments,
      pilot_inner_folds_source = session$inner_folds, pilot_reference_counts = tables$reference$counts))
    captions <- c("# Single-session diagnostic", "",
      "The first panel shows every original block and the saved label for each split.",
      "The second panel counts held-out blocks reaching choice 4 for each outcome.",
      "The reference count table reproduces the original whole-session numerators and denominators.")
  } else {
    captions <- render_heldout_cohort(tables, report, include_mouse = include_mouse)
  }
  writeLines(captions, file.path(report, "captions.md"))
  report
}

# Inputs are a figure directory and named list of plain data frames. Writes
# one CSV per frame, preserving full keys and leaving missing cells blank.
write_heldout_figure_tables <- function(directory, tables) {
  for (name in names(tables)) {
    utils::write.csv(tables[[name]], file.path(directory, paste0(name, ".csv")), row.names = FALSE, na = "")
  }
  invisible(NULL)
}

# Inputs are the saved cohort tables and a writable report directory. Writes
# cohort figures and optional mouse figures with their source data; returns captions.
render_heldout_cohort <- function(tables, report, include_mouse = TRUE) {
  reference_effects <- transform(tables$reference$inference, design = "whole_session", portion = "whole",
                                 comparison = "whole_session")
  reference_curves <- transform(tables$reference$cohort_estimates, design = "whole_session", portion = "whole")
  split_curves <- tables$split$cohort_estimates
  split_effects <- tables$split$inference
  curves <- list(heldout_curve_rows(reference_curves, "whole_session"))
  effects <- list(reference_effects)
  for (portion in c("shared", "heldout")) {
    comparison <- paste0("five_fold_", portion)
    selected <- split_curves[split_curves$design == "five_fold" & split_curves$portion == portion, ]
    curves[[length(curves) + 1L]] <- heldout_curve_rows(selected, comparison)
    infer <- split_effects[split_effects$design == "five_fold" & split_effects$portion == portion, ]
    effects[[length(effects) + 1L]] <- transform(infer, comparison = comparison)
  }
  common <- Reduce(intersect, lapply(curves, names))
  curves <- do.call(rbind, lapply(curves, function(data) data[common]))
  common <- Reduce(intersect, lapply(effects, names))
  effects <- do.call(rbind, lapply(effects, function(data) data[common]))
  draw_heldout_curves(curves, file.path(report, "behavioral_curves.png"))
  draw_heldout_effects(effects, file.path(report, "effect_estimates.png"))
  write_heldout_figure_tables(report, list(behavioral_curves_source = curves, effect_estimates_source = effects,
                                          split_comparison = split_effects))
  for (mouse in if (include_mouse) sort(unique(tables$session_index$mouse)) else character()) {
    name <- paste0("mouse_comparison_", mouse)
    data <- heldout_mouse_plot_data(tables$split, mouse)
    draw_heldout_mouse(data, mouse, file.path(report, paste0(name, ".png")))
    write_heldout_figure_tables(report, stats::setNames(list(data$differences), paste0(name, "_source")))
  }
  averages <- effects[effects$comparison == "five_fold_heldout" & effects$contrast == "average", ]
  summary <- ifelse(is.finite(averages$mean_pp),
    sprintf("%+.2f pp (n = %d, primary Holm p = %s)", averages$mean_pp, averages$n_paired,
      ifelse(is.finite(averages$p_t_holm), format.pval(averages$p_t_holm, digits = 3L), "unavailable")),
    "unavailable")
  c("# Behavioral curves", "",
    "Previous-side choice after a switch, Blocks still contributing, and Accuracy after the first correct choice.",
    "The ribbons show one sample SD across paired mice. Choice 0 is a descriptive accuracy anchor.", "",
    "# Paired choice differences", "",
    "Met minus unmet in percentage points, with pointwise 95% t intervals. The paired t-test with Holm adjustment is primary.",
    paste("Five-fold held-out four-choice averages for", gsub("_", " ", averages$outcome), "were", paste0(summary, ".")),
    "Differences across designs can reflect overlapping events, changing support, or time within a session.", "",
    "# Individual mice", "",
    "Mouse curves and differences use five-fold held-out data. Source tables show paired fold IDs and session support.")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 2L || args[1L] != "--run-dir") stop("Usage: Rscript plot_context_switch_heldout.R --run-dir PATH")
  cat(plot_context_switch_heldout(args[2L]), "\n", sep = "")
}
