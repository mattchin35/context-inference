# Build the new main plots from the saved whole-session reporting inputs.

for (.report_source_frame in rev(sys.frames())) {
  if (!is.null(.report_source_frame$ofile)) {
    .report_source_dir <- dirname(normalizePath(.report_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.report_source_dir, "plot_tts_session_classification.R"), local = TRUE)
source(file.path(.report_source_dir, "context_switch_engagement.R"), local = TRUE)
rm(.report_source_frame, .report_source_dir)

report_group_names <- stats::setNames(c("Criterion met", "Criterion unmet", "Unavailable"), classification_groups)

# Args: trials has one row per trial from the worked session, with integer
# cur_trial and cur_block, state_int and action (0 = right, 1 = left), and
# binary correct and reward. CSV side codes may be character if the session
# also has uncoded trials. block_ix is the integer worked block with a
# preceding block and a correct choice. The optional anchor and next choice
# are verified integer recorded trial IDs. Returns a ggplot in recorded trials.
plot_report_trial_strip <- function(trials, block_ix, anchor_trial = NULL, next_choice_trial = NULL) {
  ordered <- trials[order(trials$cur_trial), ]
  block <- ordered[ordered$cur_block == block_ix, ]
  previous <- attr(trials, "previous_side")
  if (is.null(previous)) previous <- tail(ordered$state_int[ordered$cur_trial < block$cur_trial[1L]], 1L)
  first_correct <- if (is.null(anchor_trial)) which(block$correct == 1L & block$action %in% 0:1)[1L] else
    match(anchor_trial, block$cur_trial)
  next_choice <- if (is.null(next_choice_trial)) which(seq_len(nrow(block)) > first_correct &
    block$action %in% 0:1)[1L] else match(next_choice_trial, block$cur_trial)
  preceding_choices <- seq_len(first_correct - 1L)
  tts <- sum(block$action[preceding_choices] %in% 0:1)
  shown <- head(block, max(first_correct + 2L, next_choice, na.rm = TRUE))
  shown$choice <- c("R", "L", "No choice")[match(shown$action, 0:1, nomatch = 3L)]
  shown$correctness <- ifelse(shown$choice == "No choice", "-", ifelse(shown$correct == 1L, "Correct", "Error"))
  shown$phase <- "Following choices"
  shown$phase[preceding_choices] <- "Before switch"
  shown$phase[first_correct] <- "First correct"

  annotations <- data.frame(
    cur_trial = c(shown$cur_trial[1L], shown$cur_trial[first_correct], shown$cur_trial[next_choice]),
    label = c("Block entry", "First correct", "Next choice")
  )
  side_names <- c("Right", "Left")
  ggplot2::ggplot(shown, ggplot2::aes(x = cur_trial)) +
    ggplot2::geom_tile(ggplot2::aes(y = 2, fill = phase), width = .93, height = 2.8) +
    ggplot2::geom_text(ggplot2::aes(label = choice), y = 3, fontface = "bold") +
    ggplot2::geom_text(ggplot2::aes(label = correctness), y = 2) +
    ggplot2::geom_text(ggplot2::aes(label = ifelse(is.na(reward), "-", ifelse(reward == 1L, "Rewarded", "Unrewarded"))), y = 1) +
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

# Args: keyed reference labels with full session IDs; fitted block rows with
# original integer IDs; a list keyed by session with verified accuracy and
# persistence detail and optional normalized engagement timing. The override
# is NULL or a met session, earlier unmet session and original block ID.
# Returns the worked example, recorded trial IDs and displayed attempts, or a
# reason when no pair with a jointly eligible fitted block can be selected.
select_report_example <- function(labels, blocks, trial_detail, override = NULL) {
  starts <- labels$session_start
  if (is.null(starts)) starts <- strptime(sub("^.*_(\\d{4}-\\d{2}-\\d{2}_\\d{6})$", "\\1", labels$session,
    perl = TRUE), "%Y-%m-%d_%H%M%S", tz = "UTC")
  labels$start <- as.POSIXct(starts, tz = "UTC")
  met <- labels[labels$label %in% "criterion-met", ]
  unmet <- labels[labels$label %in% "criterion-unmet", ]
  met <- met[order(met$start, met$mouse, met$session), ]
  unmet <- unmet[order(-as.numeric(unmet$start), unmet$mouse, unmet$session), ]
  if (!is.null(override)) {
    met <- met[met$session == override[[1L]], ]
    unmet <- unmet[unmet$session == override[[2L]], ]
  }
  for (i in seq_len(nrow(met))) {
    owner <- met[i, ]
    earlier <- unmet[which(unmet$mouse == owner$mouse & unmet$start < owner$start), ]
    if (!nrow(earlier)) next
    candidates <- blocks$block_ix[blocks$mouse == owner$mouse & blocks$session == owner$session]
    if (!is.null(override)) candidates <- intersect(candidates, as.integer(override[[3L]]))
    data <- trial_detail[[owner$session]]
    if (is.null(data$accuracy) || is.null(data$persistence)) next
    for (block_ix in sort(candidates)) {
      example <- report_example_block(data, block_ix)
      if (!is.null(example)) return(c(list(mouse = owner$mouse, met_session = owner$session,
        unmet_session = earlier$session[1L], block_ix = block_ix), example))
    }
  }
  if (!is.null(override)) stop("The requested example lacks an eligible same-mouse pair and fitted block.", call. = FALSE)
  list(met_session = NULL, reason = "No earlier unmet session and later met session share an eligible worked example.")
}

# Args: verified one-session outcome tables and optional normalized timing,
# plus one original block ID. Returns recorded example events and plotted
# rows, or NULL unless accuracy and persistence have the same first correct.
report_example_block <- function(data, block_ix) {
  accuracy <- data$accuracy[data$accuracy$block_ix == block_ix, ]
  persistence <- data$persistence[data$persistence$block_ix == block_ix, ]
  yes <- c("true", "t", "1")
  accuracy_position <- as.character(accuracy$choice_trial_after_first_correct)
  accuracy_included <- tolower(accuracy$include_trial_in_session_metric) %in% yes &
    tolower(accuracy$include_block_in_session_metric) %in% yes
  switch <- tolower(persistence$include_trial_in_session_metric) %in% yes &
    tolower(persistence$include_block_in_session_metric) %in% yes & tolower(persistence$stay) %in% c("false", "f", "0")
  anchor <- as.integer(accuracy$cur_trial[accuracy_included & accuracy_position %in% "0"])
  next_choice <- as.integer(accuracy$cur_trial[accuracy_included & accuracy_position %in% "1"])
  switch_trial <- as.integer(persistence$cur_trial[switch])
  if (length(anchor) != 1L || length(next_choice) != 1L || anyNA(c(anchor, next_choice)) ||
      next_choice <= anchor || !identical(anchor, switch_trial)) return(NULL)
  timing <- data$timing
  latency <- FALSE
  if (!is.null(timing) && nrow(timing) > 0L) {
    anchor_row <- match(anchor, timing$cur_trial)
    next_row <- match(next_choice, timing$cur_trial)
    if (isTRUE(next_row == anchor_row + 1L)) {
      pair <- timing[c(anchor_row, next_row), , drop = FALSE]
      latency <- summarize_engagement_session(pair)$session_counts$n_post_omission == 1L
    }
    timing$cur_block <- timing$block_ix
    timing$state_int <- match(timing$correct_side, c("right", "left")) - 1L
    trials <- timing[timing$block_ix %in% c(tail(sort(unique(timing$block_ix[timing$block_ix < block_ix])), 1L), block_ix), ]
  } else {
    # Outcome detail establishes the two choices even if raw timing is missing.
    trials <- data.frame(cur_trial = accuracy$cur_trial, cur_block = block_ix,
      state_int = match(accuracy$correct_side, c("right", "left")) - 1L,
      action = if (is.null(accuracy$action_side)) accuracy$action else
        match(accuracy$action_side, c("right", "left")) - 1L,
      correct = ifelse(accuracy$cur_trial < anchor, 0L, as.integer(tolower(accuracy$correct) %in% yes)),
      reward = NA_integer_)
    # Use the previous context from the persistence evidence as a plot attribute.
    attr(trials, "previous_side") <- match(persistence$previous_context_side[which(switch)], c("right", "left")) - 1L
  }
  list(anchor_trial = anchor, next_choice_trial = next_choice, post_omission_latency = latency, trials = trials)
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
# The nonnegative slope limit uses choices per previous reward. slope_inclusive
# is a logical scalar. Returns a ggplot comparing paired slopes.
plot_report_penalty_slopes <- function(features, abs_slope_limit = .5, slope_inclusive = FALSE) {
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
  cutoffs <- unique(c(-abs_slope_limit, abs_slope_limit))
  limits <- range(c(paired$minimum, paired$one_se, cutoffs))
  if (diff(limits) == 0) limits <- limits + c(-.1, .1)

  ggplot2::ggplot(counts, ggplot2::aes(x = minimum, y = one_se)) +
    ggplot2::geom_abline(slope = 1, intercept = 0, colour = "#747C84") +
    ggplot2::geom_vline(xintercept = cutoffs, colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_hline(yintercept = cutoffs, colour = "#4F5862", linetype = "dashed") +
    ggplot2::geom_point(ggplot2::aes(size = n_pairs), colour = classification_group_colors[1L], alpha = .75) +
    ggplot2::geom_label(data = origin, ggplot2::aes(label = paste(n_pairs, "pairs")), hjust = -.2, vjust = 1.8) +
    ggplot2::coord_equal(xlim = limits, ylim = limits) +
    ggplot2::scale_size_area(max_size = 7, name = "Sessions at point") +
    ggplot2::labs(x = "lambda.min slope (choices per previous reward)",
      y = "lambda.1se slope (choices per previous reward)",
      subtitle = sprintf("Slope condition: %s %s", if (slope_inclusive) "inclusive cutoffs" else "strictly between",
                         paste(sprintf("%+g", c(-abs_slope_limit, abs_slope_limit)), collapse = " and "))) +
    classification_plot_theme()
}

# Args: features is exposure_source.csv keyed by mouse, session and feature,
# with label and numeric value. cutoffs has feature and cutoff in matching
# units. example_ids is the character vector of the full worked session IDs.
# Returns a ggplot of the signed slope and the two features identified by the
# active cutoffs, with a separate y axis for each feature's physical units.
plot_report_rule_features <- function(features, cutoffs, example_ids) {
  feature_ids <- unique(cutoffs$feature)
  feature_labels <- unname(classification_feature_names()[feature_ids])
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
    ggplot2::facet_wrap(~panel, scales = "free_y", drop = FALSE) +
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
