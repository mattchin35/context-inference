# Light-background inspection figures built from saved SAC TTS numeric results.

# Build exact long-form session coordinates and explicit exemplar references.
# Args: parameters data.frame of per-session fit summaries; exemplars data.frame
#   with name/intercept/reward_slope/residual_sd. Counts/SD are trials; slopes are
#   trials per previous rewarded trial. Returns data.frame(source,parameter,value,
#   name,mouse,session), using rewards_only/lambda.min session fits exclusively.
tts_parameter_distribution_data <- function(parameters, exemplars) {
  selected <- parameters[parameters$model_formula == "rewards_only" &
                           parameters$lambda_choice == "lambda.min", , drop = FALSE]
  rows <- list()
  for (parameter in c("intercept", "reward_slope", "residual_sd")) {
    rows[[length(rows) + 1L]] <- data.frame(
      source = "session", parameter = parameter, value = selected[[parameter]],
      name = selected$session, mouse = selected$mouse, session = selected$session,
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1L]] <- data.frame(
      source = "exemplar", parameter = parameter, value = exemplars[[parameter]],
      name = exemplars$name, mouse = NA_character_, session = NA_character_,
      stringsAsFactors = FALSE
    )
  }
  data <- do.call(rbind, rows)
  data[is.finite(data$value), , drop = FALSE]
}

# Summarize actual fixed-exemplar errors separately from its specified noise SD.
# Args: predictions data.frame with mouse/session/exemplar, residual (trials),
#   exemplar_residual_sd (trials). Returns one row per mouse/session/exemplar,
#   with mean_error, sample residual_sd (n-1), reference_sd and n_blocks.
tts_exemplar_error_data <- function(predictions) {
  empty <- data.frame(mouse = character(), session = character(), exemplar = character(),
                       mean_error = numeric(), residual_sd = numeric(),
                       reference_sd = numeric(), n_blocks = integer())
  if (!nrow(predictions)) return(empty)
  groups <- split(seq_len(nrow(predictions)),
                  interaction(predictions$mouse, predictions$session, predictions$exemplar, drop = TRUE))
  rows <- list()
  for (indices in groups) {
    values <- predictions$residual[indices]
    values <- values[is.finite(values)]
    first <- predictions[indices[1], ]
    rows[[length(rows) + 1L]] <- data.frame(
      mouse = first$mouse, session = first$session, exemplar = first$exemplar,
      mean_error = if (length(values)) mean(values) else NA_real_,
      residual_sd = if (length(values) > 1L) stats::sd(values) else NA_real_,
      reference_sd = first$exemplar_residual_sd, n_blocks = length(values),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

# Plot saved candidate IC deltas; retain failed/singular/convergence labels.
# Args: comparison_df data.frame with model_id/delta_AIC/delta_BIC/status.
# Returns ggplot with numeric long data (criterion,delta,model_id,diagnostic).
plot_tts_model_comparison <- function(comparison_df) {
  rows <- list()
  for (criterion in c("AIC", "BIC")) {
    rows[[criterion]] <- data.frame(
      criterion = criterion, delta = comparison_df[[paste0("delta_", criterion)]],
      model_id = comparison_df$model_id, diagnostic = comparison_df$status,
      stringsAsFactors = FALSE
    )
  }
  data <- do.call(rbind, rows)
  ggplot2::ggplot(data, ggplot2::aes(x = model_id, y = delta, fill = diagnostic)) +
    ggplot2::geom_col(na.rm = TRUE) + ggplot2::facet_wrap(~criterion, scales = "free_y") +
    ggplot2::labs(title = "Mixed-model comparison", x = "Candidate model", y = "Difference from minimum criterion",
                   fill = "Fit status")
}

# Plot observed blocks and the two primary saved lambda.min session fits.
# Args: blocks data.frame(n,p); predictions aligned saved table, TTS in trials,
#   nrew in rewarded trials. Returns ggplot; no fitting or file operations.
plot_tts_session_fit <- function(blocks, predictions) {
  data <- predictions[predictions$lambda_choice == "lambda.min" &
                        predictions$row_id %in% blocks$row_id, , drop = FALSE]
  data$description <- ifelse(data$model_formula == "rewards_only", "Overall: no side adjustment",
                             "Interaction: side-specific intercept and slope")
  data <- data[order(data$description, data$side, data$nrew), ]
  ggplot2::ggplot(data, ggplot2::aes(x = nrew, y = tts, color = side)) +
    ggplot2::geom_point(alpha = 0.55, size = 2) +
    ggplot2::geom_line(ggplot2::aes(y = predicted_tts, group = side), linewidth = 0.9) +
    ggplot2::facet_wrap(~description) +
    ggplot2::labs(title = "Individual-session TTS fits", x = "Previous rewarded trials (rewarded trials)",
                   y = "Trials before first correct choice (trials)", color = "Block side")
}

# Add consistent readable styling and a wrapped cohort/model caption.
# Args: plot ggplot, caption character(1). Returns ggplot; all backgrounds opaque.
tts_light_plot <- function(plot, caption) {
  panel_theme <- plot$theme
  plot + ggplot2::theme_bw(base_size = 15) +
    ggplot2::theme(
      text = ggplot2::element_text(color = "black"),
      axis.text = ggplot2::element_text(color = "black"),
      plot.title = ggplot2::element_text(face = "bold", size = 18),
      plot.subtitle = ggplot2::element_text(size = 12),
      plot.caption = ggplot2::element_text(hjust = 0, size = 11, lineheight = 1.05),
      plot.background = ggplot2::element_rect(fill = "white", color = NA),
      panel.background = ggplot2::element_rect(fill = "white", color = NA),
      legend.position = "bottom"
    ) + ggplot2::labs(caption = paste(strwrap(caption, width = 115), collapse = "\n")) + panel_theme
}

# Construct a caption with explicit counts and the selected scientific scope.
# Args: result saved list; detail character(1); session_id NULL or character(1).
# Returns character(1), no data transformation or inference.
tts_figure_caption <- function(result, detail, session_id = NULL) {
  audit <- result$audit
  if (!is.null(session_id)) audit <- audit[audit$session == session_id, , drop = FALSE]
  count <- length(unique(audit$session))
  n_mice <- length(unique(audit$mouse))
  counts <- paste0(n_mice, if (n_mice == 1L) " mouse; " else " mice; ", count, " session", if (count != 1L) "s" else "",
                    "; ", sum(audit$included), " eligible of ", nrow(audit), " blocks.")
  caveat <- if (count == 1L) " Single-session view; no cohort distribution or cluster conclusion." else
    " Session summaries have equal session weight; sessions are repeated observations within mice."
  paste0(counts, " ", detail, caveat)
}

# Bundle one figure and its exact numeric source for the export boundary.
# Args: id/caption character(1), plot ggplot or NULL, data data.frame.
# Returns named list; a NULL plot with kind='3d' requests the explicit base device.
tts_figure_panel <- function(id, plot, data, caption, kind = "ggplot") {
  list(id = id, plot = plot, data = data, caption = caption, kind = kind)
}

# Build F1 block-count/exclusion and empirical response/predictor panels.
# Args: result saved result list. Returns list of figure-panel lists in trial units.
tts_overview_panels <- function(result) {
  caption <- tts_figure_caption(result, "First blocks and invalid/missing TTS or rewards are reported in the audit; immediate correctness is zero TTS.")
  audit <- result$audit
  if (!nrow(audit)) stop("No audit rows available for cohort overview.")
  counts <- stats::aggregate(rep(1L, nrow(audit)), audit[, c("mouse", "included")], sum)
  names(counts)[3] <- "n_blocks"
  counts$eligibility <- ifelse(counts$included, "Included", "Excluded")
  count_plot <- ggplot2::ggplot(counts, ggplot2::aes(mouse, n_blocks, fill = eligibility)) +
    ggplot2::geom_col() + ggplot2::labs(title = "Block inclusion by mouse", x = "Mouse", y = "Blocks", fill = "Eligibility")
  panels <- list(tts_figure_panel("F1_counts", count_plot, counts, caption))
  reasons <- audit
  reasons$exclusion_reason[reasons$included] <- "included"
  exclusions <- stats::aggregate(rep(1L, nrow(reasons)), reasons[, c("mouse", "exclusion_reason")], sum)
  names(exclusions)[3] <- "n_blocks"
  exclusion_plot <- ggplot2::ggplot(exclusions, ggplot2::aes(exclusion_reason, n_blocks, fill = mouse)) +
    ggplot2::geom_col(position = "dodge") + ggplot2::coord_flip() +
    ggplot2::labs(title = "Audit reasons", x = "Reason (combined reasons remain combined)", y = "Blocks", fill = "Mouse")
  panels[[length(panels) + 1L]] <- tts_figure_panel("F1_exclusions", exclusion_plot, exclusions, caption)
  if (nrow(result$blocks)) {
    for (variable in c("tts", "nrew")) {
      label <- if (variable == "tts") "TTS (trials before first correct choice)" else "Previous rewarded trials (rewarded trials)"
      data <- result$blocks[, c("row_id", "mouse", "session", variable), drop = FALSE]
      names(data)[4] <- "value"
      plot <- ggplot2::ggplot(data, ggplot2::aes(value, fill = mouse)) +
        ggplot2::geom_histogram(binwidth = 1, boundary = -0.5, position = "identity", alpha = 0.55) +
        ggplot2::labs(title = paste("Observed", label), x = label, y = "Blocks", fill = "Mouse")
      panels[[length(panels) + 1L]] <- tts_figure_panel(paste0("F1_", variable), plot, data, caption)
    }
  }
  panels
}

# Build F3 from saved observed-block predictions, without evaluating/refitting models.
# Args: result saved cohort, model_id character(1). Returns one-panel list.
tts_population_panels <- function(result, model_id) {
  if (is.null(result$population)) stop("No population fit in this single-session result.")
  data <- result$population$predictions
  data <- data[data$model_id == model_id & is.finite(data$predicted_tts), , drop = FALSE]
  if (!nrow(data)) stop("No finite saved predictions for selected population model ", model_id, ".")
  data$line_group <- ifelse(data$prediction_type == "population", as.character(data$side),
                            paste(data$session, data$side, sep = ":"))
  data <- data[order(data$prediction_type, data$line_group, data$nrew), ]
  diagnostic <- result$population$comparison$status[result$population$comparison$model_id == model_id]
  caption <- tts_figure_caption(result, paste0(model_id, " is shown by explicit selection, not automatic ranking. Fit status: ",
    diagnostic, ". Population lines use fixed effects; conditional lines include session deviations. No uncertainty bands are implied."))
  plot <- ggplot2::ggplot(data, ggplot2::aes(nrew, tts, color = side)) +
    ggplot2::geom_point(alpha = 0.2, size = 1.2) +
    ggplot2::geom_line(ggplot2::aes(y = predicted_tts, group = line_group), linewidth = 0.7, alpha = 0.7) +
    ggplot2::facet_wrap(~prediction_type) + ggplot2::labs(
      title = paste("Overall mixed-model relationship:", model_id), subtitle = paste("Exploratory selection; fit status:", diagnostic),
      x = "Previous rewarded trials (rewarded trials)", y = "TTS (trials)", color = "Block side")
  list(tts_figure_panel("F3_relationship", plot, data, caption))
}

# Build F4 for one explicitly identified session, with fit status and residuals.
# Args: result saved list, session_id character(1). Returns panel list.
tts_session_panels <- function(result, session_id) {
  blocks <- result$blocks[result$blocks$session == session_id, , drop = FALSE]
  data <- result$predictions[result$predictions$session == session_id &
                              result$predictions$lambda_choice == "lambda.min", , drop = FALSE]
  if (!nrow(data)) stop("No fitted predictions for session ", session_id, ".")
  statuses <- result$status[result$status$session == session_id, , drop = FALSE]
  detail <- paste0("Session ", session_id, ". Elastic net alpha ", result$meta$alpha,
                    ", lambda.min. Fit status: ", paste(statuses$model_formula, statuses$status, collapse = "; "),
                    ". Lines are in-sample fits over observed reward support; residual = observed minus fitted.")
  caption <- tts_figure_caption(result, detail, session_id)
  fit_plot <- plot_tts_session_fit(blocks, data)
  residual_plot <- ggplot2::ggplot(data, ggplot2::aes(nrew, residual, color = side)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray40") + ggplot2::geom_point(size = 2, alpha = 0.6) +
    ggplot2::facet_wrap(~model_formula) + ggplot2::labs(
      title = "Session residuals", x = "Previous rewarded trials (rewarded trials)", y = "Residual (trials)", color = "Block side")
  list(tts_figure_panel("F4_fits", fit_plot, data, caption),
       tts_figure_panel("F4_residuals", residual_plot, data, caption))
}

# Build F5 primary session histograms with exact exemplar reference values.
# Args: result saved list. Returns one-panel list; each session contributes once.
tts_distribution_panels <- function(result) {
  data <- tts_parameter_distribution_data(result$parameters, result$exemplars)
  sessions <- data[data$source == "session", ]
  references <- data[data$source == "exemplar", ]
  if (!nrow(sessions)) stop("No finite side-free fitted session parameters.")
  data$parameter_label <- tts_parameter_labels(data$parameter)
  sessions$parameter_label <- tts_parameter_labels(sessions$parameter)
  references$parameter_label <- tts_parameter_labels(references$parameter)
  plot <- ggplot2::ggplot(data, ggplot2::aes(value)) +
    ggplot2::geom_histogram(data = sessions, bins = 15, fill = "gray65", color = "white") +
    ggplot2::geom_vline(data = references, ggplot2::aes(xintercept = value, color = name), linewidth = 0.8, linetype = "dashed") +
    ggplot2::facet_wrap(~parameter_label, scales = "free_x") +
    ggplot2::labs(title = "Side-free session parameter distributions", x = "Parameter value (units in panel)",
                   y = "Sessions", color = "Exemplar reference")
  caption <- tts_figure_caption(result, "Coordinates and sample residual SD come from tts ~ nrew at lambda.min. Dashed lines show specified exemplars, not estimated group centers.")
  mouse_plot <- ggplot2::ggplot(data, ggplot2::aes(value, mouse)) +
    ggplot2::geom_boxplot(data = sessions, fill = "gray85", outlier.shape = NA, width = 0.5) +
    ggplot2::geom_point(data = sessions, size = 2, alpha = 0.6) +
    ggplot2::geom_vline(data = references, ggplot2::aes(xintercept = value, color = name), linewidth = 0.7, linetype = "dashed") +
    ggplot2::facet_wrap(~parameter_label, scales = "free_x") +
    ggplot2::labs(title = "Side-free parameters by mouse", x = "Parameter value (units in panel)", y = "Mouse",
                   color = "Exemplar reference")
  list(tts_figure_panel("F5_distributions", plot, data, caption),
       tts_figure_panel("F5_by_mouse", mouse_plot, data, caption))
}

# Return human-readable coordinate labels with physical units.
# Args: parameters character vector. Returns character vector of equal length.
tts_parameter_labels <- function(parameters) {
  labels <- c(intercept = "Intercept (trials)", reward_slope = "Slope (trials / rewarded trial)", residual_sd = "Residual SD (trials)")
  unname(labels[parameters])
}

# Build one coordinate row per finite primary session plus each exemplar.
# Args: result saved list. Returns data.frame with intercept/slope/SD in native units.
tts_coordinate_data <- function(result) {
  parameters <- result$parameters
  data <- parameters[parameters$model_formula == "rewards_only" & parameters$lambda_choice == "lambda.min",
                       c("mouse", "session", "intercept", "reward_slope", "residual_sd"), drop = FALSE]
  data$source <- "session"
  data$name <- data$session
  data <- data[stats::complete.cases(data[, c("intercept", "reward_slope", "residual_sd")]), ]
  references <- result$exemplars
  references$source <- "exemplar"
  references$mouse <- NA_character_
  references$session <- NA_character_
  rbind(data, references[, names(data), drop = FALSE])
}

# Build static F6 coordinates and three readable pairwise projections.
# Args: result saved list. Returns panel list; 3D rendering is at export boundary.
tts_space_panels <- function(result) {
  data <- tts_coordinate_data(result)
  if (!any(data$source == "session")) stop("No finite side-free session coordinates.")
  caption <- tts_figure_caption(result, "Side-free lambda.min intercept, slope and sample residual SD. Crosses are specified exemplars. Apparent proximity is descriptive and is not a clustering test.")
  panels <- list(tts_figure_panel("F6_3d", NULL, data, caption, kind = "3d"))
  pairs <- list(c("intercept", "reward_slope"), c("intercept", "residual_sd"), c("reward_slope", "residual_sd"))
  for (pair in pairs) {
    source <- data
    source$x <- source[[pair[1]]]
    source$y <- source[[pair[2]]]
    source$display_group <- ifelse(source$source == "exemplar", "Exemplar", source$mouse)
    plot <- ggplot2::ggplot(source, ggplot2::aes(x, y, color = display_group, shape = source)) +
      ggplot2::geom_point(size = 3, alpha = 0.8) +
      ggplot2::scale_shape_manual(values = c(session = 16, exemplar = 4)) +
      ggplot2::labs(title = "Session parameter space", x = tts_parameter_labels(pair[1]),
                     y = tts_parameter_labels(pair[2]), color = "Mouse / reference", shape = "Source")
    panels[[length(panels) + 1L]] <- tts_figure_panel(paste0("F6_", pair[1], "_", pair[2]), plot, source, caption)
  }
  panels
}

# Render explicit static 3D coordinates on a new white PNG device.
# Args: data from tts_coordinate_data(), path character(1), caption character(1).
# Returns invisible NULL. Axes retain trials, trials/rewarded trial, and trials.
render_tts_3d <- function(data, path, caption) {
  grDevices::png(path, width = 2200, height = 1700, res = 180, bg = "white")
  on.exit(grDevices::dev.off())
  graphics::par(mar = c(7, 4, 4, 4), bg = "white", fg = "black", col.axis = "black", col.lab = "black", cex = 1.1)
  x <- range(data$intercept, finite = TRUE)
  y <- range(data$reward_slope, finite = TRUE)
  z <- range(data$residual_sd, finite = TRUE)
  if (diff(x) == 0) x <- x + c(-0.5, 0.5)
  if (diff(y) == 0) y <- y + c(-0.5, 0.5)
  if (diff(z) == 0) z <- z + c(-0.5, 0.5)
  projection <- graphics::persp(x, y, matrix(z[1], nrow = 2, ncol = 2), zlim = z,
                                 theta = 40, phi = 25, col = "white", border = "gray75",
                                 xlab = "Intercept (trials)", ylab = "Slope (trials / rewarded trial)",
                                 zlab = "Residual SD (trials)", ticktype = "detailed",
                                 main = "Session parameter space: static 3D")
  projected <- grDevices::trans3d(data$intercept, data$reward_slope, data$residual_sd, projection)
  groups <- ifelse(data$source == "exemplar", "Exemplar", data$mouse)
  levels <- unique(groups)
  colors <- stats::setNames(grDevices::hcl.colors(length(levels), "Dark 3"), levels)
  graphics::points(projected, pch = ifelse(data$source == "exemplar", 4, 16), col = colors[groups], cex = 1.4)
  graphics::legend("topright", legend = levels, col = colors,
                     pch = ifelse(levels == "Exemplar", 4, 16), bty = "n", cex = 0.9)
  graphics::mtext(paste(strwrap(caption, width = 120), collapse = "\n"), side = 1, line = 4.3, cex = 0.75)
  invisible(NULL)
}

# Build F7 paired side parameters and explicit left-minus-right differences.
# Args: result saved list. Returns figure-panel list in coefficient-native units.
tts_asymmetry_panels <- function(result) {
  parameters <- result$parameters
  parameters <- parameters[parameters$model_formula == "rewards_x_side" & parameters$lambda_choice == "lambda.min", ]
  parameters <- parameters[is.finite(parameters$left_intercept) & is.finite(parameters$right_intercept), ]
  if (!nrow(parameters)) stop("No identifiable side-interaction parameters.")
  paired <- list()
  differences <- list()
  for (parameter in c("intercept", "reward_slope")) {
    for (side in c("right", "left")) {
      paired[[length(paired) + 1L]] <- data.frame(mouse = parameters$mouse, session = parameters$session,
        parameter = tts_parameter_labels(parameter), side = factor(side, levels = c("right", "left")),
        value = parameters[[paste0(side, "_", parameter)]], stringsAsFactors = FALSE)
    }
    differences[[parameter]] <- data.frame(mouse = parameters$mouse, session = parameters$session,
      parameter = tts_parameter_labels(parameter),
      value = parameters[[paste0("left_", parameter)]] - parameters[[paste0("right_", parameter)]])
  }
  paired <- do.call(rbind, paired)
  differences <- do.call(rbind, differences)
  plot <- ggplot2::ggplot(paired, ggplot2::aes(side, value, group = session, color = mouse)) +
    ggplot2::geom_line(alpha = 0.6) + ggplot2::geom_point(size = 2) +
    ggplot2::facet_wrap(~parameter, scales = "free_y") +
    ggplot2::labs(title = "Session side asymmetry", x = "Block side", y = "Parameter value (units in panel)", color = "Mouse")
  delta_plot <- ggplot2::ggplot(differences, ggplot2::aes(value, fill = mouse)) +
    ggplot2::geom_histogram(bins = 15, alpha = 0.6, position = "identity") +
    ggplot2::geom_vline(xintercept = 0, linetype = "dashed") + ggplot2::facet_wrap(~parameter, scales = "free_x") +
    ggplot2::labs(title = "Left-minus-right parameter differences", x = "Difference (units in panel)", y = "Sessions", fill = "Mouse")
  caption <- tts_figure_caption(result, "Interaction elastic-net fits at lambda.min. Connected points belong to one session; differences are left minus right. Intercept offsets describe zero rewards and may extrapolate beyond observed rewards.")
  list(tts_figure_panel("F7_paired", plot, paired, caption),
       tts_figure_panel("F7_differences", delta_plot, differences, caption))
}

# Build F8 fixed exemplar lines and their actual mean error/residual SD.
# Args: result saved list. Returns panel list; fixed exemplar values are unchanged.
tts_exemplar_panels <- function(result) {
  data <- result$exemplar_predictions
  if (!nrow(data)) stop("No eligible exemplar prediction rows.")
  data <- data[order(data$exemplar, data$nrew), ]
  lines <- ggplot2::ggplot(data, ggplot2::aes(nrew, tts)) +
    ggplot2::geom_point(ggplot2::aes(color = mouse), alpha = 0.3, size = 1.3) +
    ggplot2::geom_line(ggplot2::aes(y = predicted_tts), color = "black", linewidth = 0.8) +
    ggplot2::facet_wrap(~exemplar) + ggplot2::labs(title = "Fixed exemplar means over observed rewards",
      x = "Previous rewarded trials (rewarded trials)", y = "TTS (trials)", color = "Mouse")
  errors <- tts_exemplar_error_data(data)
  values <- list()
  for (metric in c("mean_error", "residual_sd")) {
    row <- errors
    row$metric <- if (metric == "mean_error") "Mean prediction error (trials)" else "Actual error SD (trials)"
    row$value <- row[[metric]]
    values[[metric]] <- row
  }
  values <- do.call(rbind, values)
  references <- unique(values[values$metric == "Actual error SD (trials)", c("exemplar", "metric", "reference_sd")])
  error_plot <- ggplot2::ggplot(values, ggplot2::aes(exemplar, value, color = mouse)) +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = 0.4), size = 2.2, na.rm = TRUE) +
    ggplot2::geom_hline(yintercept = 0, color = "gray70") +
    ggplot2::geom_point(data = references, ggplot2::aes(x = exemplar, y = reference_sd),
                        color = "black", shape = 4, size = 4, inherit.aes = FALSE) +
    ggplot2::facet_wrap(~metric, scales = "free_y") +
    ggplot2::labs(title = "Actual fixed-exemplar errors by session", x = "Exemplar", y = "Error summary (trials)", color = "Mouse")
  caption <- tts_figure_caption(result, "Specified exemplar means are not refit. Errors are observed minus exemplar prediction. Mean error and sample error SD are separate; black crosses in the SD panel show specified exemplar SD. These names do not establish inference or RL.")
  list(tts_figure_panel("F8_means", lines, data, caption),
       tts_figure_panel("F8_errors", error_plot, values, caption))
}

# Build F9 residual diagnostics and lambda.min versus lambda.1se sensitivity.
# Args: result saved list. Returns panel list; residuals/counts retain original units.
tts_diagnostic_panels <- function(result) {
  data <- result$predictions[result$predictions$lambda_choice == "lambda.min", , drop = FALSE]
  if (!nrow(data)) stop("No fitted residuals available for diagnostics.")
  data$block_ix <- result$blocks$block_ix[match(data$row_id, result$blocks$row_id)]
  caption <- tts_figure_caption(result, "Elastic-net in-sample residuals, observed minus fitted, at lambda.min. Block order uses original within-session indices. Normal Q-Q and penalty sensitivity are diagnostics, not held-out prediction tests.")
  panels <- list()
  xvariables <- c(predicted_tts = "Fitted TTS (trials)", nrew = "Previous rewarded trials (rewarded trials)",
                  side = "Block side", block_ix = "Original within-session block index")
  for (variable in names(xvariables)) {
    source <- data
    source$x <- source[[variable]]
    plot <- ggplot2::ggplot(source, ggplot2::aes(x, residual, color = side)) +
      ggplot2::geom_hline(yintercept = 0, color = "gray50") + ggplot2::geom_point(alpha = 0.5, size = 1.5) +
      ggplot2::facet_wrap(~model_formula) + ggplot2::labs(title = "Residual diagnostics", x = xvariables[[variable]],
        y = "Residual (trials)", color = "Block side")
    panels[[length(panels) + 1L]] <- tts_figure_panel(paste0("F9_residual_", variable), plot, source, caption)
  }
  qq <- ggplot2::ggplot(data, ggplot2::aes(sample = residual, color = side)) +
    ggplot2::stat_qq(alpha = 0.6) + ggplot2::facet_wrap(~model_formula) +
    ggplot2::labs(title = "Residual normal Q-Q inspection", x = "Theoretical standard-normal quantile",
                   y = "Observed residual quantile (trials)", color = "Block side")
  panels[[length(panels) + 1L]] <- tts_figure_panel("F9_qq", qq, data, caption)
  parameters <- result$parameters
  primary <- parameters[parameters$lambda_choice == "lambda.min", ]
  conservative <- parameters[parameters$lambda_choice == "lambda.1se", ]
  keys <- paste(primary$session, primary$model_formula)
  matched <- match(keys, paste(conservative$session, conservative$model_formula))
  sensitivity <- list()
  for (parameter in c("intercept", "reward_slope", "residual_sd")) {
    sensitivity[[parameter]] <- data.frame(mouse = primary$mouse, session = primary$session,
      model_formula = primary$model_formula, parameter = tts_parameter_labels(parameter),
      lambda_min = primary[[parameter]], lambda_1se = conservative[[parameter]][matched])
  }
  sensitivity <- do.call(rbind, sensitivity)
  sensitivity <- sensitivity[is.finite(sensitivity$lambda_min) & is.finite(sensitivity$lambda_1se), ]
  if (nrow(sensitivity)) {
    # Swapped invisible coordinates give both axes the same per-panel range.
    plot <- ggplot2::ggplot(sensitivity, ggplot2::aes(lambda_min, lambda_1se, color = mouse)) +
      ggplot2::geom_blank(ggplot2::aes(x = lambda_1se, y = lambda_min)) +
      ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
      ggplot2::geom_point(size = 2) + ggplot2::facet_wrap(~parameter + model_formula, scales = "free") +
      ggplot2::labs(title = "Penalty-choice sensitivity", x = "lambda.min parameter value", y = "lambda.1se parameter value", color = "Mouse")
    panels[[length(panels) + 1L]] <- tts_figure_panel("F9_penalty", plot, sensitivity, caption)
  }
  panels
}

# Dispatch the nine explicitly specified figure groups; no model fitting occurs.
# Args: result saved contract, figure F1-F9, session_id and model_id character(1).
# Returns figure-panel list, or an informative error for an unavailable group.
tts_figure_panels <- function(result, figure, session_id, model_id) {
  switch(figure,
    F1 = tts_overview_panels(result),
    F2 = {
      if (is.null(result$population)) stop("No population comparison in this single-session result.")
      caption <- tts_figure_caption(result, "All candidates use identical blocks and ML likelihood. Lower AIC/BIC is preferred; singular and convergence statuses remain visible. Model selection is not forced.")
      plot <- plot_tts_model_comparison(result$population$comparison)
      formulas <- result$population$comparison
      formulas$display_y <- rev(seq_len(nrow(formulas)))
      formulas$display_label <- paste0(formulas$model_id, ": ", formulas$formula)
      formula_plot <- ggplot2::ggplot(formulas, ggplot2::aes(x = 0, y = display_y, label = display_label)) +
        ggplot2::geom_text(hjust = 0, family = "mono", size = 5.7) +
        ggplot2::scale_x_continuous(limits = c(0, 1)) +
        ggplot2::labs(title = "Mixed-model candidate formulas", x = NULL, y = NULL) +
        ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                         panel.grid = ggplot2::element_blank())
      list(tts_figure_panel("F2_comparison", plot, plot$data, caption),
           tts_figure_panel("F2_formulas", formula_plot, formulas, caption))
    },
    F3 = tts_population_panels(result, model_id),
    F4 = tts_session_panels(result, session_id),
    F5 = tts_distribution_panels(result),
    F6 = tts_space_panels(result),
    F7 = tts_asymmetry_panels(result),
    F8 = tts_exemplar_panels(result),
    F9 = tts_diagnostic_panels(result)
  )
}
