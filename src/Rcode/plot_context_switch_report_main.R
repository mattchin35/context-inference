# Build the new main plots from the saved whole-session reporting inputs.

for (.report_source_frame in rev(sys.frames())) {
  if (!is.null(.report_source_frame$ofile)) {
    .report_source_dir <- dirname(normalizePath(.report_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.report_source_dir, "plot_tts_session_classification.R"), local = TRUE)
rm(.report_source_frame, .report_source_dir)

report_group_names <- stats::setNames(c("Criterion met", "Criterion unmet", "Unavailable"), classification_groups)

# Args: trials has one row per trial from the worked session, with integer
# cur_trial and cur_block, state_int and action (0 = right, 1 = left), and
# binary correct and reward. CSV side codes may be character if the session
# also has uncoded trials. block_ix is the integer worked block with a
# preceding block and a correct choice. Returns a ggplot in recorded trials.
plot_report_trial_strip <- function(trials, block_ix) {
  ordered <- trials[order(trials$cur_trial), ]
  block <- ordered[ordered$cur_block == block_ix, ]
  previous <- tail(ordered$state_int[ordered$cur_trial < block$cur_trial[1L]], 1L)
  first_correct <- which(block$correct == 1L & block$action %in% 0:1)[1L]
  preceding_choices <- seq_len(first_correct - 1L)
  tts <- sum(block$action[preceding_choices] %in% 0:1)
  shown <- head(block, first_correct + 2L)
  shown$choice <- c("R", "L", "No choice")[match(shown$action, 0:1, nomatch = 3L)]
  shown$correctness <- ifelse(shown$choice == "No choice", "-", ifelse(shown$correct == 1L, "Correct", "Error"))
  shown$phase <- "Following choices"
  shown$phase[preceding_choices] <- "Before switch"
  shown$phase[first_correct] <- "First correct"

  annotations <- data.frame(
    cur_trial = c(shown$cur_trial[1L], shown$cur_trial[first_correct], shown$cur_trial[first_correct + 1L]),
    label = c("Block entry", "First correct", "Next choice")
  )
  side_names <- c("Right", "Left")
  ggplot2::ggplot(shown, ggplot2::aes(x = cur_trial)) +
    ggplot2::geom_tile(ggplot2::aes(y = 2, fill = phase), width = .93, height = 2.8) +
    ggplot2::geom_text(ggplot2::aes(label = choice), y = 3, fontface = "bold") +
    ggplot2::geom_text(ggplot2::aes(label = correctness), y = 2) +
    ggplot2::geom_text(ggplot2::aes(label = ifelse(reward == 1L, "Rewarded", "Unrewarded")), y = 1) +
    ggplot2::geom_text(data = annotations, ggplot2::aes(y = 3.68, label = label), fontface = "bold") +
    ggplot2::scale_fill_manual(values = c("Before switch" = "#F5E7DA",
      "First correct" = "#D5E9F4", "Following choices" = "#F0F2F4"), guide = "none") +
    ggplot2::scale_x_continuous(breaks = shown$cur_trial) +
    ggplot2::scale_y_continuous(breaks = 1:3, labels = c("Reward", "Correctness", "Choice"),
      expand = ggplot2::expansion(mult = c(.05, .12))) +
    ggplot2::labs(x = "Recorded trial", y = NULL,
      subtitle = sprintf("Previous correct side: %s    New correct side: %s",
                         side_names[match(previous, 0:1)], side_names[match(block$state_int[1L], 0:1)]),
      caption = sprintf("Trials to switch (TTS) was %d choices.", tts)) +
    classification_plot_theme() +
    ggplot2::theme(panel.grid = ggplot2::element_blank(),
      panel.border = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank())
}

# Args: plot_rows is session_plot_data.csv for one session. Rows are keyed by
# model_formula, lambda_choice, and either block_ix or a side-specific endpoint
# (row_type is block or fit_line). nrew counts previous-block rewards. tts and
# predicted_tts are choices. block_ix is the integer block to highlight.
# by_side is a logical scalar. Returns a ggplot with shared axes across
# correct-side facets, or a single panel counting all blocks at each coordinate.
plot_report_example_fit <- function(plot_rows, block_ix, by_side = TRUE) {
  additive <- plot_rows[plot_rows$model_formula == "rewards_plus_side" &
                          plot_rows$lambda_choice == "lambda.min", ]
  additive$side <- factor(additive$side, levels = c("left", "right"),
                          labels = c("Left correct", "Right correct"))
  blocks <- additive[additive$row_type == "block", ]
  fit <- additive[additive$row_type == "fit_line", ]
  highlight <- blocks[blocks$block_ix == block_ix, ]
  coordinates <- if (by_side) c("side", "nrew", "tts") else c("nrew", "tts")
  counts <- stats::aggregate(list(n_blocks = rep(1L, nrow(blocks))), blocks[coordinates], sum)
  size_breaks <- ggplot2::waiver()
  if (!by_side) {
    max_count <- max(counts$n_blocks)
    size_breaks <- round(seq(1, max_count, length.out = min(4L, max_count)))
  }
  plot <- ggplot2::ggplot(counts, ggplot2::aes(x = nrew, y = tts)) +
    ggplot2::geom_line(data = fit, ggplot2::aes(y = predicted_tts, group = side),
      colour = "#343B43", linewidth = .9) +
    ggplot2::geom_point(ggplot2::aes(size = n_blocks), colour = classification_group_colors[1L], alpha = .8) +
    ggplot2::geom_point(data = highlight, shape = 1, size = 8, stroke = 1, colour = "#272B30") +
    ggplot2::geom_text(data = highlight, ggplot2::aes(label = paste("Block", block_ix)),
      hjust = -.3, vjust = -1, colour = "#272B30") +
    ggplot2::scale_size_area(max_size = 6, name = "Blocks at point", breaks = size_breaks) +
    ggplot2::labs(x = "Previous-block rewards", y = "Trials to switch (choices)") +
    classification_plot_theme()
  if (by_side) plot <- plot + ggplot2::facet_wrap(~side)
  plot
}

# Args: features is features.csv with mouse, session, status, model_formula,
# lambda_choice and signed average_reward_slope (choices per previous reward).
# Successful additive rows are unique by mouse, session and lambda_choice.
# Returns a ggplot comparing paired slopes in the original units.
plot_report_penalty_slopes <- function(features) {
  valid <- features[features$status == "ok" & features$model_formula == "rewards_plus_side",
                    c("mouse", "session", "lambda_choice", "average_reward_slope")]
  keys <- c("mouse", "session")
  minimum <- valid[valid$lambda_choice == "lambda.min", c(keys, "average_reward_slope")]
  one_se <- valid[valid$lambda_choice == "lambda.1se", c(keys, "average_reward_slope")]
  if (anyDuplicated(minimum[keys]) || anyDuplicated(one_se[keys])) {
    stop("Expected one slope per mouse, session and penalty.", call. = FALSE)
  }
  names(minimum)[3L] <- "minimum"
  names(one_se)[3L] <- "one_se"
  paired <- merge(minimum, one_se, by = keys)
  counts <- stats::aggregate(list(n_pairs = rep(1L, nrow(paired))), paired[c("minimum", "one_se")], sum)
  origin <- counts[counts$minimum == 0 & counts$one_se == 0, ]
  limits <- range(c(paired$minimum, paired$one_se, -.5, .5))

  ggplot2::ggplot(counts, ggplot2::aes(x = minimum, y = one_se)) +
    ggplot2::geom_abline(slope = 1, intercept = 0, colour = "#747C84") +
    ggplot2::geom_vline(xintercept = c(-.5, .5), colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_hline(yintercept = c(-.5, .5), colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_point(ggplot2::aes(size = n_pairs), colour = classification_group_colors[1L], alpha = .75) +
    ggplot2::geom_label(data = origin, ggplot2::aes(label = paste(n_pairs, "pairs")), hjust = -.2, vjust = 1.8) +
    ggplot2::coord_equal(xlim = limits, ylim = limits) +
    ggplot2::scale_size_area(max_size = 7, name = "Sessions at point") +
    ggplot2::labs(x = "lambda.min slope (choices per previous reward)",
      y = "lambda.1se slope (choices per previous reward)",
      subtitle = "Slope condition: strictly between -0.5 and +0.5") +
    classification_plot_theme()
}

# Args: features is exposure_source.csv keyed by mouse, session and feature,
# with label and numeric value. cutoffs has feature and cutoff in matching
# units. example_ids is the character vector of the full worked session IDs.
# Returns a ggplot showing signed B (choices per previous reward), A (choices
# at zero previous rewards), and residual IQR (choices), with free y axes.
plot_report_rule_features <- function(features, cutoffs, example_ids) {
  feature_ids <- c("B", "A", "residual_iqr")
  feature_labels <- c("B: choices per previous reward", "A: choices at zero rewards", "Residual IQR: choices")
  values <- features[features$feature %in% feature_ids & is.finite(features$value), ]
  guides <- cutoffs[cutoffs$feature %in% feature_ids, ]
  values$panel <- factor(values$feature, levels = feature_ids, labels = feature_labels)
  guides$panel <- factor(guides$feature, levels = feature_ids, labels = feature_labels)

  # Use the same small horizontal offsets for a session in all three facets.
  sessions <- unique(values[c("mouse", "session")])
  sessions <- sessions[order(sessions$mouse, sessions$session), ]
  sessions$offset <- rep(seq(-.22, .22, length.out = 23L), length.out = nrow(sessions))
  values <- merge(values, sessions, by = c("mouse", "session"))
  values$column <- match(values$label, classification_groups) + values$offset
  highlighted <- values[values$session %in% example_ids, ]
  ggplot2::ggplot(values, ggplot2::aes(x = column, y = value)) +
    ggplot2::geom_hline(data = guides, ggplot2::aes(yintercept = cutoff), colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_point(ggplot2::aes(colour = label), size = 1.8, alpha = .6) +
    ggplot2::geom_point(data = highlighted, shape = 21, ggplot2::aes(fill = label),
      size = 3.1, stroke = .85, colour = "#272B30") +
    ggplot2::facet_wrap(~panel, scales = "free_y") +
    ggplot2::scale_x_continuous(breaks = seq_along(classification_groups),
      labels = unname(report_group_names), expand = ggplot2::expansion(add = .3)) +
    classification_color_scale() +
    ggplot2::scale_fill_manual(values = stats::setNames(classification_group_colors, classification_groups)) +
    ggplot2::guides(colour = "none", fill = "none") +
    ggplot2::labs(x = NULL, y = NULL) +
    classification_plot_theme() +
    ggplot2::theme(panel.grid.major.x = ggplot2::element_blank(), panel.grid.minor.x = ggplot2::element_blank())
}

# Args: points is session_points.csv keyed by mouse and session, with the
# saved numeric session_order (recorded position within mouse) and label.
# Returns a ggplot with one row per mouse and one point per session.
plot_report_timeline <- function(points) {
  points$mouse <- factor(points$mouse, levels = rev(sort(unique(points$mouse))))
  ggplot2::ggplot(points, ggplot2::aes(x = session_order, y = mouse, colour = label)) +
    ggplot2::geom_point(size = 2.5) +
    ggplot2::scale_colour_manual(values = stats::setNames(classification_group_colors, classification_groups),
      breaks = classification_groups, labels = report_group_names) +
    ggplot2::labs(x = "Recorded session position within mouse", y = NULL, colour = NULL) +
    classification_plot_theme()
}

# Args: differences is mouse_differences.csv keyed by mouse, outcome and
# contrast. difference_pp is the saved criterion-met minus criterion-unmet
# estimate in percentage points. Returns a ggplot of the four-choice averages.
plot_report_choice_averages <- function(differences) {
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  averages <- differences[differences$contrast == "average" & differences$outcome %in% outcomes, ]
  averages$outcome <- factor(averages$outcome, levels = outcomes,
    labels = c("Previous-side choice after switch", "Accuracy after first correct choice"))
  averages$mouse <- factor(averages$mouse, levels = rev(sort(unique(averages$mouse))))
  ggplot2::ggplot(averages, ggplot2::aes(x = difference_pp, y = mouse)) +
    ggplot2::geom_vline(xintercept = 0, colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_point(size = 2.7, colour = classification_group_colors[1L]) +
    ggplot2::facet_wrap(~outcome) +
    ggplot2::labs(x = "Criterion-met minus criterion-unmet (percentage points)", y = NULL) +
    classification_plot_theme()
}
