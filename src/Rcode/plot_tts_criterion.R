# Render paired criterion features and optional raw-session fits from saved results.

# Read a required report CSV while preserving its saved field names.
# Args: run_dir existing directory, name character(1) table stem.
# Returns data.frame with saved rows and columns.
read_criterion_report_csv <- function(run_dir, name) {
  path <- file.path(run_dir, paste0(name, ".csv"))
  if (!file.exists(path)) stop("Missing saved criterion table: ", path, call. = FALSE)
  utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
}

# Create a fresh output directory without replacing an earlier report.
# Args: run_dir normalized existing path. Returns absolute new report path.
new_criterion_report_directory <- function(run_dir) {
  stamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  stem <- file.path(run_dir, "figures", paste0("criterion_report_", stamp))
  candidate <- stem
  suffix <- 1L
  repeat {
    if (dir.create(candidate, recursive = TRUE, showWarnings = FALSE)) {
      return(normalizePath(candidate, mustWork = TRUE))
    }
    if (!file.exists(candidate)) stop("Could not create criterion report directory: ", candidate, call. = FALSE)
    candidate <- paste0(stem, "_", suffix)
    suffix <- suffix + 1L
  }
}

# Convert paired coefficient rows to a keyed plotting table for B, A and S.
# Args: paired data.frame from paired_features.csv, with additive/interaction
#   values, statuses and signed differences. Returns 3*n_pairs rows, retaining
#   unavailable sessions with NA coordinates and explicit paired coverage.
criterion_paired_plot_data <- function(paired) {
  mappings <- data.frame(feature = c("B", "A", "S"),
    additive = c("average_reward_slope_additive", "average_intercept_additive", "residual_sd_additive"),
    interaction = c("average_reward_slope_interaction", "average_intercept_interaction", "residual_sd_interaction"),
    difference = c("delta_average_reward_slope", "delta_average_intercept", "delta_residual_sd"),
    unit = c("choices per previous rewarded trial", "choices", "choices"), stringsAsFactors = FALSE)
  required <- c("mouse", "session", "lambda_choice", "status_additive", "status_interaction",
    mappings$additive, mappings$interaction, mappings$difference)
  if (!all(required %in% names(paired))) stop("paired_features.csv has an unexpected schema.", call. = FALSE)
  session_total <- length(unique(paired$session))
  rows <- list()
  for (feature_index in seq_len(nrow(mappings))) {
    map <- mappings[feature_index, ]
    available <- !is.na(paired$status_additive) & !is.na(paired$status_interaction) &
      paired$status_additive == "ok" & paired$status_interaction == "ok" &
      is.finite(paired[[map$additive]]) & is.finite(paired[[map$interaction]])
    rows[[feature_index]] <- data.frame(mouse = paired$mouse, session = paired$session,
      feature = map$feature, lambda_choice = paired$lambda_choice,
      additive = ifelse(available, paired[[map$additive]], NA_real_),
      interaction = ifelse(available, paired[[map$interaction]], NA_real_),
      delta = ifelse(available, paired[[map$difference]], NA_real_),
      paired_n = ave(as.integer(available), paired$lambda_choice, FUN = function(values) sum(values, na.rm = TRUE)),
      unavailable_n = ave(as.integer(!available), paired$lambda_choice, FUN = function(values) sum(values, na.rm = TRUE)),
      unit = map$unit, available = available, stringsAsFactors = FALSE)
  }
  do.call(rbind, rows)
}

# Derive common x/y bounds for the two penalty rows within each feature.
# Args: plot_data from criterion_paired_plot_data(). Returns data.frame(3, p)
# with identical x/y limits for both penalties and ±0.5 guide values for B.
criterion_paired_feature_limits <- function(plot_data) {
  rows <- lapply(c("B", "A", "S"), function(feature) {
    values <- c(plot_data$additive[plot_data$feature == feature],
                plot_data$interaction[plot_data$feature == feature])
    values <- values[is.finite(values)]
    if (feature == "B") values <- c(values, -0.5, 0.5)
    bounds <- if (length(values)) range(values) else c(-0.5, 0.5)
    span <- diff(bounds)
    padding <- if (span > 0) span * 0.08 else max(abs(bounds), 1) * 0.08
    lower <- bounds[1L] - padding
    upper <- bounds[2L] + padding
    data.frame(feature = feature, x_min = lower, x_max = upper, y_min = lower,
      y_max = upper, identity_y = 1,
      guide_lower = if (feature == "B") -0.5 else NA_real_,
      guide_upper = if (feature == "B") 0.5 else NA_real_, stringsAsFactors = FALSE)
  })
  do.call(rbind, rows)
}

# Summarize strict slope-pass changes at fixed penalty and across penalties.
# Args: features data.frame from features.csv. Returns separate rows for
# across_formulas and across_penalties, with available and changed counts.
criterion_slope_condition_summary <- function(features) {
  rows <- list()
  for (penalty in c("lambda.min", "lambda.1se")) {
    subset <- features[features$lambda_choice == penalty, , drop = FALSE]
    changed <- available <- logical()
    for (session in unique(subset$session)) {
      selected <- subset[subset$session == session, , drop = FALSE]
      additive <- selected[selected$model_formula == "rewards_plus_side", ]
      interaction <- selected[selected$model_formula == "rewards_x_side", ]
      is_available <- nrow(additive) == 1L && nrow(interaction) == 1L &&
        !is.na(additive$slope_pass) && !is.na(interaction$slope_pass)
      available <- c(available, is_available)
      changed <- c(changed, if (is_available) additive$slope_pass != interaction$slope_pass else NA)
    }
    rows[[length(rows) + 1L]] <- data.frame(comparison_scope = "across_formulas", feature = "B",
      lambda_choice = penalty, model_formula = NA_character_, n_sessions = length(available),
      n_available = sum(available), n_unavailable = sum(!available), n_changed = sum(changed %in% TRUE),
      n_unchanged = sum(changed %in% FALSE), stringsAsFactors = FALSE)
  }
  for (formula in c("rewards_plus_side", "rewards_x_side")) {
    subset <- features[features$model_formula == formula, , drop = FALSE]
    changed <- available <- logical()
    for (session in unique(subset$session)) {
      selected <- subset[subset$session == session, , drop = FALSE]
      minimum <- selected[selected$lambda_choice == "lambda.min", ]
      one_se <- selected[selected$lambda_choice == "lambda.1se", ]
      is_available <- nrow(minimum) == 1L && nrow(one_se) == 1L &&
        !is.na(minimum$slope_pass) && !is.na(one_se$slope_pass)
      available <- c(available, is_available)
      changed <- c(changed, if (is_available) minimum$slope_pass != one_se$slope_pass else NA)
    }
    rows[[length(rows) + 1L]] <- data.frame(comparison_scope = "across_penalties", feature = "B",
      lambda_choice = "both", model_formula = formula, n_sessions = length(available),
      n_available = sum(available), n_unavailable = sum(!available), n_changed = sum(changed %in% TRUE),
      n_unchanged = sum(changed %in% FALSE), stringsAsFactors = FALSE)
  }
  do.call(rbind, rows)
}

# List every available pass/fail crossing between formulas and penalty choices.
# Args: features data.frame from features.csv with strict slope_pass booleans.
# Returns data.frame rows keyed by mouse/session/comparison scope and conditions.
criterion_slope_condition_crossings <- function(features) {
  rows <- list()
  for (penalty in c("lambda.min", "lambda.1se")) {
    selected <- features[features$lambda_choice == penalty, , drop = FALSE]
    for (session in unique(selected$session)) {
      pair <- selected[selected$session == session, , drop = FALSE]
      additive <- pair[pair$model_formula == "rewards_plus_side", ]
      interaction <- pair[pair$model_formula == "rewards_x_side", ]
      if (nrow(additive) == 1L && nrow(interaction) == 1L &&
          !is.na(additive$slope_pass) && !is.na(interaction$slope_pass) &&
          additive$slope_pass != interaction$slope_pass) {
        rows[[length(rows) + 1L]] <- data.frame(comparison_scope = "across_formulas",
          mouse = additive$mouse, session = session, feature = "B", lambda_choice = penalty,
          first_condition = "rewards_plus_side", second_condition = "rewards_x_side",
          model_formula = NA_character_,
          first_pass = additive$slope_pass, second_pass = interaction$slope_pass,
          stringsAsFactors = FALSE)
      }
    }
  }
  for (formula in c("rewards_plus_side", "rewards_x_side")) {
    selected <- features[features$model_formula == formula, , drop = FALSE]
    for (session in unique(selected$session)) {
      pair <- selected[selected$session == session, , drop = FALSE]
      minimum <- pair[pair$lambda_choice == "lambda.min", ]
      one_se <- pair[pair$lambda_choice == "lambda.1se", ]
      if (nrow(minimum) == 1L && nrow(one_se) == 1L && !is.na(minimum$slope_pass) &&
          !is.na(one_se$slope_pass) && minimum$slope_pass != one_se$slope_pass) {
        rows[[length(rows) + 1L]] <- data.frame(comparison_scope = "across_penalties",
          mouse = minimum$mouse, session = session, feature = "B", lambda_choice = "both",
          model_formula = formula, first_condition = "lambda.min", second_condition = "lambda.1se",
          first_pass = minimum$slope_pass, second_pass = one_se$slope_pass,
          stringsAsFactors = FALSE)
      }
    }
  }
  if (!length(rows)) return(data.frame(comparison_scope = character(), mouse = character(),
    session = character(), feature = character(), lambda_choice = character()))
  do.call(rbind, rows)
}

# Build saved-session raw points and coefficient-derived fit line endpoints.
# Args: result list from result.rds containing blocks, features, predictions, meta.
# Returns a data.frame combining raw block rows and two endpoints per
# model_formula/lambda_choice/side, with TTS in choices and nrew in rewards.
criterion_session_plot_data <- function(result) {
  if (!is.list(result) || !all(c("blocks", "features", "predictions", "meta") %in% names(result))) {
    stop("Session result must contain blocks, features, predictions and meta.", call. = FALSE)
  }
  blocks <- result$blocks
  features <- result$features
  required_blocks <- c("row_id", "mouse", "session", "block_ix", "tts", "nrew", "side")
  required_features <- c("model_formula", "lambda_choice", "status", "coefficient_intercept",
    "coefficient_prev_n_rewarded", "coefficient_block_side_left", "coefficient_prev_n_rewarded_block_side_left",
    "residual_sd", "right_n_blocks", "left_n_blocks", "right_min_nrew", "right_max_nrew",
    "left_min_nrew", "left_max_nrew", "right_n_zero", "left_n_zero",
    "right_intercept_extrapolated", "left_intercept_extrapolated")
  if (!all(required_blocks %in% names(blocks)) || !all(required_features %in% names(features))) {
    stop("Saved session result has an unexpected blocks/features schema.", call. = FALSE)
  }
  raw_rows <- list()
  line_rows <- list()
  for (index in seq_len(nrow(features))) {
    feature <- features[index, , drop = FALSE]
    key <- blocks$session == feature$session
    selected_blocks <- blocks[key, , drop = FALSE]
    if (!nrow(selected_blocks)) next
    raw_rows[[length(raw_rows) + 1L]] <- data.frame(row_type = "block", row_id = selected_blocks$row_id,
      mouse = selected_blocks$mouse, session = selected_blocks$session, block_ix = selected_blocks$block_ix,
      model_formula = feature$model_formula, lambda_choice = feature$lambda_choice, side = selected_blocks$side,
      nrew = selected_blocks$nrew, tts = selected_blocks$tts, predicted_tts = NA_real_,
      fit_status = feature$status,
      residual_sd = feature$residual_sd, right_n_blocks = feature$right_n_blocks, left_n_blocks = feature$left_n_blocks,
      right_n_zero = feature$right_n_zero, left_n_zero = feature$left_n_zero,
      right_intercept_extrapolated = feature$right_intercept_extrapolated,
      left_intercept_extrapolated = feature$left_intercept_extrapolated,
      stringsAsFactors = FALSE)
    if (!isTRUE(feature$status == "ok")) next
    for (side in c("right", "left")) {
      side_rows <- selected_blocks[selected_blocks$side == side, , drop = FALSE]
      if (!nrow(side_rows)) next
      reward_range <- range(side_rows$nrew)
      for (reward in reward_range) {
        is_left <- as.numeric(side == "left")
        fitted <- feature$coefficient_intercept + feature$coefficient_prev_n_rewarded * reward +
          feature$coefficient_block_side_left * is_left +
          feature$coefficient_prev_n_rewarded_block_side_left * reward * is_left
        line_rows[[length(line_rows) + 1L]] <- data.frame(row_type = "fit_line", row_id = NA_character_,
          mouse = feature$mouse, session = feature$session, block_ix = NA_real_,
          model_formula = feature$model_formula, lambda_choice = feature$lambda_choice, side = side,
          nrew = reward, tts = NA_real_, predicted_tts = fitted, fit_status = feature$status,
          residual_sd = feature$residual_sd,
          right_n_blocks = feature$right_n_blocks, left_n_blocks = feature$left_n_blocks,
          right_n_zero = feature$right_n_zero, left_n_zero = feature$left_n_zero,
          right_intercept_extrapolated = feature$right_intercept_extrapolated,
          left_intercept_extrapolated = feature$left_intercept_extrapolated,
          stringsAsFactors = FALSE)
      }
    }
  }
  result <- c(raw_rows, line_rows)
  if (!length(result)) {
    return(data.frame(row_type = character(), row_id = character(), mouse = character(),
      session = character(), block_ix = numeric(), model_formula = character(),
      lambda_choice = character(), side = character(), nrew = numeric(), tts = numeric(),
      predicted_tts = numeric(), fit_status = character(), residual_sd = numeric(),
      right_n_blocks = integer(), left_n_blocks = integer(), right_n_zero = integer(),
      left_n_zero = integer(), right_intercept_extrapolated = logical(), left_intercept_extrapolated = logical()))
  }
  data <- do.call(rbind, result)
  data$side <- factor(data$side, levels = c("right", "left"))
  data
}

# Apply the project's light plotting style with opaque white backgrounds.
# Args: ggplot object, caption character(1), show_legend logical(1). Returns a ggplot object.
criterion_light_plot <- function(plot, caption, show_legend = FALSE) {
  plot + ggplot2::theme_bw(base_size = 9) +
    ggplot2::theme(text = ggplot2::element_text(color = "black"),
      axis.text = ggplot2::element_text(color = "black", size = 7),
      axis.title = ggplot2::element_text(color = "black", size = 8),
      plot.title = ggplot2::element_text(face = "bold", size = 10),
      plot.subtitle = ggplot2::element_text(size = 8),
      plot.caption = ggplot2::element_text(hjust = 0, size = 8),
      legend.position = if (show_legend) "bottom" else "none",
      plot.background = ggplot2::element_rect(fill = "white", color = NA),
      panel.background = ggplot2::element_rect(fill = "white", color = NA),
      plot.margin = ggplot2::margin(5, 8, 5, 8)) +
    ggplot2::labs(caption = if (nzchar(caption)) paste(strwrap(caption, width = 100), collapse = "\n") else NULL)
}

# Save paired cohort values, limits, rankings and crossing summaries.
# Args: run tables named list and report_dir absolute path. Returns the six-panel
# ggplot objects keyed by feature/penalty in stable order for light PNG export.
write_criterion_paired_report <- function(tables, report_dir) {
  paired <- tables$paired_features
  plot_data <- criterion_paired_plot_data(paired)
  limits <- criterion_paired_feature_limits(plot_data)
  for (index in seq_len(nrow(plot_data))) {
    bound <- limits[limits$feature == plot_data$feature[index], ]
    plot_data$x_min[index] <- bound$x_min
    plot_data$x_max[index] <- bound$x_max
    plot_data$y_min[index] <- bound$y_min
    plot_data$y_max[index] <- bound$y_max
  }
  utils::write.csv(plot_data, file.path(report_dir, "paired_plot_data.csv"), row.names = FALSE, na = "")
  utils::write.csv(limits, file.path(report_dir, "paired_feature_limits.csv"), row.names = FALSE, na = "")
  ranking <- plot_data[plot_data$available & is.finite(plot_data$delta),
    c("mouse", "session", "feature", "lambda_choice", "additive", "interaction", "delta"), drop = FALSE]
  ranking$abs_delta <- abs(ranking$delta)
  ranking <- ranking[order(ranking$feature, ranking$lambda_choice, -ranking$abs_delta, ranking$session), ]
  utils::write.csv(ranking, file.path(report_dir, "ranked_absolute_deltas.csv"), row.names = FALSE)
  summary <- criterion_slope_condition_summary(tables$features)
  crossings <- criterion_slope_condition_crossings(tables$features)
  utils::write.csv(summary, file.path(report_dir, "slope_condition_summary.csv"), row.names = FALSE, na = "")
  utils::write.csv(crossings, file.path(report_dir, "slope_condition_crossings.csv"), row.names = FALSE, na = "")

  feature_names <- c(B = "Mean reward slope", A = "Equal-side intercept", S = "Residual SD")
  feature_units <- c(B = "choices per previous rewarded trial", A = "choices", S = "choices")
  penalty_names <- c("lambda.min" = "lambda.min", "lambda.1se" = "lambda.1se")
  plots <- list()
  for (penalty in names(penalty_names)) for (feature in names(feature_names)) {
    source <- plot_data[plot_data$lambda_choice == penalty & plot_data$feature == feature, , drop = FALSE]
    bound <- limits[limits$feature == feature, ]
    valid <- source[source$available, , drop = FALSE]
    paired_n <- if (nrow(source)) source$paired_n[1L] else 0L
    unavailable_n <- if (nrow(source)) source$unavailable_n[1L] else 0L
    plot <- ggplot2::ggplot(valid, ggplot2::aes(x = additive, y = interaction)) +
      ggplot2::geom_abline(slope = 1, intercept = 0, color = "gray45", linetype = "dashed") +
      ggplot2::geom_point(ggplot2::aes(color = mouse), size = 2, alpha = 0.8) +
      ggplot2::scale_x_continuous(limits = c(bound$x_min, bound$x_max), expand = c(0, 0)) +
      ggplot2::scale_y_continuous(limits = c(bound$y_min, bound$y_max), expand = c(0, 0)) +
      ggplot2::scale_color_discrete(limits = unique(plot_data$mouse)) +
      ggplot2::labs(title = paste0(feature, " ", feature_names[[feature]], " - ", penalty_names[[penalty]],
        " (", feature_units[[feature]], ")"),
        subtitle = sprintf("N = %d paired, %d unavailable", paired_n, unavailable_n),
        x = "Additive", y = "Side interaction", color = NULL)
    if (feature == "B") {
      plot <- plot + ggplot2::geom_vline(xintercept = c(-0.5, 0.5), color = "firebrick", linetype = "dotted") +
        ggplot2::geom_hline(yintercept = c(-0.5, 0.5), color = "firebrick", linetype = "dotted")
    }
    plots[[paste(penalty, feature, sep = "__")]] <- criterion_light_plot(plot, "")
  }
  plots
}

# Export six paired comparisons in a 2x3 light-background PNG.
# Args: named plot list from write_criterion_paired_report(), output path.
# Returns invisible NULL after writing the six-panel image.
write_criterion_paired_png <- function(plots, path) {
  grDevices::png(path, width = 18, height = 11, units = "in", res = 160, bg = "white")
  on.exit(grDevices::dev.off(), add = TRUE)
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(nrow = 4L, ncol = 3L,
    heights = grid::unit(c(0.32, 1, 1, 0.52), c("in", "null", "null", "in")))))
  grid::grid.text("Paired session features, additive vs side interaction",
    vp = grid::viewport(layout.pos.row = 1L, layout.pos.col = 1:3),
    gp = grid::gpar(fontsize = 14, fontface = "bold"))
  grid::grid.text(paste("One point per session. Dashed line shows equality. Dotted red lines mark +/-0.5 for B.",
    "Columns show B mean reward slope, A equal-side intercept, and S residual SD. See source CSV for session IDs and units."),
    vp = grid::viewport(layout.pos.row = 4L, layout.pos.col = 1:3),
    gp = grid::gpar(fontsize = 9))
  rows <- c("lambda.min", "lambda.1se")
  columns <- c("B", "A", "S")
  for (row in seq_along(rows)) for (column in seq_along(columns)) {
    key <- paste(rows[row], columns[column], sep = "__")
    print(plots[[key]], vp = grid::viewport(layout.pos.row = row + 1L, layout.pos.col = column))
  }
  invisible(NULL)
}

# Write a requested session inspection with raw blocks and side-specific saved fits.
# Args: result list loaded from session_results$result_path and directory path.
# Returns the PNG path invisibly and saves the source CSV in report_dir.
write_criterion_session_report <- function(result, report_dir) {
  data <- criterion_session_plot_data(result)
  session <- result$features$session[1L]
  source_path <- file.path(report_dir, "session_plot_data.csv")
  png_path <- file.path(report_dir, paste0("session_fits_", make.names(session), ".png"))
  utils::write.csv(data, source_path, row.names = FALSE, na = "")
  if (!nrow(data)) {
    plot <- ggplot2::ggplot() + ggplot2::theme_void() +
      ggplot2::annotate("text", x = 0, y = 0, label = "No eligible blocks in the frozen snapshot") +
      ggplot2::labs(title = paste("Saved TTS criterion fits", session))
    ggplot2::ggsave(png_path, plot = plot, width = 8, height = 4, units = "in", dpi = 170, bg = "white")
    return(invisible(png_path))
  }
  feature_rows <- result$features
  formula_names <- c(rewards_plus_side = "Additive", rewards_x_side = "Side interaction")
  summary_lines <- vapply(seq_len(nrow(feature_rows)), function(index) {
    row <- feature_rows[index, ]
    name <- paste(formula_names[[row$model_formula]], row$lambda_choice)
    if (row$status == "ok") sprintf("%s %.2f", name, row$residual_sd) else paste(name, "unavailable")
  }, character(1))
  first_feature <- feature_rows[1L, ]
  support_text <- sprintf("Right side has %d blocks, %d at zero rewards, range %g to %g. Left side has %d blocks, %d at zero rewards, range %g to %g.",
    first_feature$right_n_blocks, first_feature$right_n_zero, first_feature$right_min_nrew, first_feature$right_max_nrew,
    first_feature$left_n_blocks, first_feature$left_n_zero, first_feature$left_min_nrew, first_feature$left_max_nrew)
  caption <- paste(c("Fit lines span each side's observed reward range.", support_text,
    paste0("In-sample residual SD (choices) for ", paste(summary_lines, collapse = ", "), ".")), collapse = " ")
  plot <- ggplot2::ggplot() +
    ggplot2::geom_point(data = data[data$row_type == "block", ],
      ggplot2::aes(x = nrew, y = tts, color = side), alpha = 0.58, size = 1.5) +
    ggplot2::geom_line(data = data[data$row_type == "fit_line", ],
      ggplot2::aes(x = nrew, y = predicted_tts, color = side, group = side), linewidth = 0.9) +
    ggplot2::facet_grid(factor(lambda_choice, levels = c("lambda.min", "lambda.1se")) ~
      factor(model_formula, levels = c("rewards_plus_side", "rewards_x_side"),
        labels = c("Additive", "Side interaction"))) +
    ggplot2::labs(title = paste("Saved TTS criterion fits", session),
      x = "Previous rewarded trials", y = "Choices before first correct", color = "Block side")
  ggplot2::ggsave(png_path, plot = criterion_light_plot(plot, caption, show_legend = TRUE), width = 13, height = 9,
    units = "in", dpi = 170, bg = "white")
  invisible(png_path)
}

# Render saved cohort paired features and optionally one session's raw fits.
# Args: run_dir character(1) completed report directory with paired/features CSVs,
#   session_support.csv, session_results.csv, metadata.rds and complete.rds;
#   session_id NULL or one exact full session ID. Values are choices and previous
#   rewarded trials, slopes are choices per rewarded trial, and block_ix retains
#   original within-session block ordering.
# Returns character(1) absolute path to a fresh report directory containing PNGs
# and CSV review artifacts. No model fitting or raw source data are loaded.
plot_tts_criterion <- function(run_dir, session_id = NULL) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required for criterion figures.", call. = FALSE)
  if (!is.character(run_dir) || length(run_dir) != 1L || is.na(run_dir) || !nzchar(run_dir) || !dir.exists(run_dir)) {
    stop("run_dir must be an existing directory path.", call. = FALSE)
  }
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  if (!file.exists(file.path(run_dir, "complete.rds"))) stop("Run is missing complete.rds.", call. = FALSE)
  metadata_path <- file.path(run_dir, "metadata.rds")
  if (!file.exists(metadata_path)) stop("Run is missing metadata.rds.", call. = FALSE)
  metadata <- readRDS(metadata_path)
  if (!is.list(metadata)) stop("metadata.rds must contain a saved metadata list.", call. = FALSE)
  tables <- list(features = read_criterion_report_csv(run_dir, "features"),
    paired_features = read_criterion_report_csv(run_dir, "paired_features"),
    session_support = read_criterion_report_csv(run_dir, "session_support"),
    session_results = read_criterion_report_csv(run_dir, "session_results"))
  if (is.null(session_id) && nrow(tables$session_results) == 1L) session_id <- tables$session_results$session[1L]
  if (!is.null(session_id) && (!is.character(session_id) || length(session_id) != 1L || is.na(session_id) || !nzchar(session_id))) {
    stop("session_id must be NULL or a single full session ID.", call. = FALSE)
  }
  if (!is.null(session_id) && !session_id %in% tables$session_results$session) {
    stop("Unknown session_id in session_results.csv: ", session_id, call. = FALSE)
  }
  report_dir <- new_criterion_report_directory(run_dir)
  paired_plots <- write_criterion_paired_report(tables, report_dir)
  write_criterion_paired_png(paired_plots, file.path(report_dir, "paired_features.png"))
  if (!is.null(session_id)) {
    row <- tables$session_results[tables$session_results$session == session_id, , drop = FALSE]
    if (nrow(row) != 1L || !file.exists(row$result_path)) stop("Missing or duplicate saved session result for ", session_id, call. = FALSE)
    result <- readRDS(row$result_path)
    write_criterion_session_report(result, report_dir)
  }
  report_files <- list.files(report_dir, full.names = TRUE)
  utils::write.csv(data.frame(path = normalizePath(report_files, mustWork = TRUE)),
    file.path(report_dir, "report_manifest.csv"), row.names = FALSE)
  report_dir
}

# CLI entry point for a saved cohort run and optional selected session.
# Args: command line --run-dir PATH [--session-id FULL_ID]. Returns manifest path.
main_tts_criterion_plot <- function() {
  arguments <- commandArgs(TRUE)
  options <- list()
  index <- 1L
  while (index <= length(arguments)) {
    option <- arguments[index]
    if (!option %in% c("--run-dir", "--session-id") || index == length(arguments)) {
      stop("Usage: Rscript plot_tts_criterion.R --run-dir PATH [--session-id FULL_ID]", call. = FALSE)
    }
    name <- if (option == "--run-dir") "run_dir" else "session_id"
    if (!is.null(options[[name]])) stop("Duplicate option: ", option, call. = FALSE)
    options[[name]] <- arguments[index + 1L]
    index <- index + 2L
  }
  if (is.null(options$run_dir)) stop("Supply --run-dir PATH.", call. = FALSE)
  report_dir <- do.call(plot_tts_criterion, options)
  cat(report_dir, "\n")
  invisible(report_dir)
}

if (sys.nframe() == 0L) main_tts_criterion_plot()
