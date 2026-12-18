# Render inspection figures from saved TTS cross-validation tables only.

# Find this script's directory for source-safe helper loading.
# Input: none. Output: character(1) absolute path to src/Rcode.
tts_cv_plot_script_directory <- function() {
  script <- NULL
  for (frame in rev(sys.frames())) {
    if (!is.null(frame$ofile)) {
      script <- frame$ofile
      break
    }
  }
  if (is.null(script)) {
    script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
    if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed = TRUE)
  }
  normalizePath(dirname(script), mustWork = TRUE)
}

.tts_cv_plot_directory <- tts_cv_plot_script_directory()
source(file.path(.tts_cv_plot_directory, "tts_plotting.R"), local = TRUE)
source(file.path(.tts_cv_plot_directory, "tts_cv.R"), local = TRUE)
rm(.tts_cv_plot_directory)

# Read a required saved CSV without altering column names or factor values.
# Args: run_dir character(1), table_name one of the required CSV basenames.
# col_classes is a named vector of CSV column types or NA for inference.
# Returns: data.frame with the saved columns and rows as written by the runner.
read_tts_cv_report_table <- function(run_dir, table_name, col_classes = NA) {
  path <- file.path(run_dir, paste0(table_name, ".csv"))
  if (!file.exists(path)) stop("Missing saved TTS CV table: ", path, call. = FALSE)
  utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, colClasses = col_classes)
}

# Allocate a fresh figure directory, preserving prior report generations.
# Args: run_dir absolute existing run path. Returns new absolute path.
create_tts_cv_figure_directory <- function(run_dir) {
  stamp <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  stem <- file.path(run_dir, "figures", paste0("report_", stamp))
  candidate <- stem
  suffix <- 1L
  repeat {
    if (dir.create(candidate, recursive = TRUE, showWarnings = FALSE)) {
      return(normalizePath(candidate, mustWork = TRUE))
    }
    if (!file.exists(candidate)) stop("Could not create figure directory: ", candidate, call. = FALSE)
    candidate <- paste0(stem, "_", suffix)
    suffix <- suffix + 1L
  }
}

# Build paired model gains at cohort, session and mouse scopes from saved scores.
# Args: contrasts data.frame from contrasts.csv with the runner's documented
# columns. Returns rows for six primary comparisons; gains are reference minus
# candidate in choices squared, so positive values favor the candidate.
tts_cv_paired_gain_data <- function(contrasts) {
  required <- c("reference_model", "candidate_model", "analysis", "scope", "weighting",
                "mouse", "session", "mse_improvement", "rmse_improvement", "n_expected",
                "n_scored", "status")
  if (!all(required %in% names(contrasts))) stop("contrasts.csv has an unexpected schema.", call. = FALSE)
  keep_scope <- contrasts$scope %in% c("session", "mouse") |
    (contrasts$scope == "cohort" & contrasts$weighting == "equal_session")
  selected <- contrasts[contrasts$analysis == "primary" & keep_scope, , drop = FALSE]
  selected$comparison <- sprintf("%s MSE \u2212 %s MSE", selected$reference_model, selected$candidate_model)
  selected$gain_mse <- selected$mse_improvement
  selected$gain_rmse <- selected$rmse_improvement
  selected$sample_label <- ifelse(selected$scope == "cohort", "Cohort",
    ifelse(selected$scope == "session", selected$session, selected$mouse))
  selected
}

# Convert complete saved session MSEs to RMSE and summarize their distribution.
# Args: data.frame with one model/session row, MSE (choices squared) and coverage.
# Returns list(points, quartiles), with one row per complete session/model and
# one row per represented model respectively. RMSE and quartiles are in choices.
tts_cv_session_rmse_data <- function(session_scores) {
  required <- c("model_id", "mouse", "session", "mse", "status", "n_expected", "n_scored")
  validate_tts_cv_columns(session_scores, required, "session_scores.csv")
  complete <- session_scores$status %in% "complete" & is.finite(session_scores$mse)
  points <- session_scores[complete, required, drop = FALSE]
  model_ids <- names(tts_cv_candidate_formulas())
  points$model_id <- factor(points$model_id, levels = model_ids)
  points$rmse <- sqrt(points$mse)
  grouped <- split(points$rmse, points$model_id, drop = TRUE)
  estimates <- t(vapply(grouped, stats::quantile, numeric(3), probs = c(0.25, 0.5, 0.75), names = FALSE))
  quartiles <- data.frame(model_id = factor(names(grouped), levels = model_ids),
                          q1 = estimates[, 1L], median = estimates[, 2L], q3 = estimates[, 3L])
  list(points = points, quartiles = quartiles)
}

# Create long residual data aligned to original block IDs for all candidates.
# Args: predictions data.frame from predictions.csv. Returns valid held-out rows
# with residuals in choices, original session-local block_ix, nrew and side.
tts_cv_residual_data <- function(predictions) {
  required <- c("row_id", "mouse", "session", "block_ix", "model_id", "nrew", "side",
                "observed_tts", "residual", "status")
  if (!all(required %in% names(predictions))) stop("predictions.csv has an unexpected schema.", call. = FALSE)
  valid <- predictions$status %in% c("ok", "warning", "singular") &
    is.finite(predictions$residual) & is.finite(predictions$observed_tts)
  data <- predictions[valid, , drop = FALSE]
  data$block_label <- paste(data$mouse, data$session, sep = " / ")
  data$side <- factor(data$side, levels = c("right", "left"))
  data
}

# Pair saved squared errors on exact row IDs to show contribution by latency.
# Args: predictions data.frame from predictions.csv and contrasts data.frame
#   from contrasts.csv. Returns matched block/comparison rows with observed TTS
#   (choices) and gain in choices squared, using the saved comparison roster.
tts_cv_latency_gain_data <- function(predictions, contrasts) {
  pairs <- unique(contrasts[contrasts$analysis == "primary" & contrasts$scope == "cohort",
    c("reference_model", "candidate_model"), drop = FALSE])
  rows <- list()
  for (index in seq_len(nrow(pairs))) {
    reference <- predictions[predictions$model_id == pairs$reference_model[index], , drop = FALSE]
    candidate <- predictions[predictions$model_id == pairs$candidate_model[index], , drop = FALSE]
    candidate_index <- match(reference$row_id, candidate$row_id)
    keep <- !is.na(candidate_index) & reference$status %in% c("ok", "warning", "singular") &
      candidate$status[candidate_index] %in% c("ok", "warning", "singular") &
      is.finite(reference$squared_error) & is.finite(candidate$squared_error[candidate_index])
    if (!any(keep)) next
    rows[[length(rows) + 1L]] <- data.frame(
      row_id = reference$row_id[keep], mouse = reference$mouse[keep], session = reference$session[keep],
      block_ix = reference$block_ix[keep], observed_tts = reference$observed_tts[keep],
      reference_model = pairs$reference_model[index], candidate_model = pairs$candidate_model[index],
      comparison = paste(pairs$reference_model[index], "to", pairs$candidate_model[index]),
      gain_mse = reference$squared_error[keep] - candidate$squared_error[candidate_index[keep]],
      stringsAsFactors = FALSE)
  }
  if (!length(rows)) {
    return(data.frame(row_id = character(), mouse = character(), session = character(),
      block_ix = numeric(), observed_tts = numeric(), reference_model = character(),
      candidate_model = character(), comparison = character(), gain_mse = numeric()))
  }
  do.call(rbind, rows)
}

# Accumulate the primary M3 minus M2 loss gap in order of observed TTS.
# Args: blocks matched block/comparison data.frame from tts_cv_latency_gain_data()
#   and manifest with one row per original eligible block (row_id and session).
# Returns one row per observed TTS (choices) with block count and additive and
# cumulative MSE contributions (choices squared). A pair without full coverage
# returns zero rows. All cutoffs retain the original equal-session weights.
tts_cv_m3_m2_cumulative_data <- function(blocks, manifest) {
  matched <- blocks[blocks$reference_model == "M3" & blocks$candidate_model == "M2", , drop = FALSE]
  order <- match(manifest$row_id, matched$row_id)
  if (!nrow(manifest) || nrow(matched) != nrow(manifest) || anyNA(order)) {
    return(data.frame(observed_tts = numeric(), n_blocks = integer(), contribution_mse = numeric(),
                      cumulative_mse = numeric()))
  }
  matched <- matched[order, , drop = FALSE]
  session_sizes <- table(manifest$session)
  denominator <- length(session_sizes) * as.numeric(session_sizes[manifest$session])
  cutoffs <- sort(unique(matched$observed_tts))
  bins <- match(matched$observed_tts, cutoffs)
  contribution <- as.numeric(rowsum(matched$gain_mse / denominator, bins))
  data.frame(observed_tts = cutoffs, n_blocks = tabulate(bins, nbins = length(cutoffs)),
             contribution_mse = contribution, cumulative_mse = cumsum(contribution))
}

# Save one figure, its exact plotting data, and its scientific caption.
# Args: plot ggplot; data data.frame; id/caption character(1); output_dir path.
# Returns one-row data.frame with absolute artifact paths and render status.
write_tts_cv_figure <- function(plot, data, id, caption, output_dir, source_data = data,
                                source_suffix = "source") {
  path <- file.path(output_dir, paste0(id, ".png"))
  source_path <- file.path(output_dir, paste0(id, "_", source_suffix, ".csv"))
  caption_path <- file.path(output_dir, paste0(id, "_caption.txt"))
  utils::write.csv(source_data, source_path, row.names = FALSE, na = "")
  writeLines(caption, caption_path)
  if (!nrow(data)) {
    plot <- ggplot2::ggplot() +
      ggplot2::annotate("text", x = 0, y = 0, label = "No valid held-out scores for this figure.") +
      ggplot2::labs(title = plot$labels$title, x = NULL, y = NULL) +
      ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                     panel.grid = ggplot2::element_blank())
  }
  error <- tryCatch({
    ggplot2::ggsave(path, plot = tts_light_plot(plot, caption), width = 13, height = 8,
      units = "in", dpi = 170, bg = "white")
    NULL
  }, error = identity)
  data.frame(figure_id = id, path = path, source_path = source_path, caption_path = caption_path,
    status = if (is.null(error)) "written" else "error",
    message = if (is.null(error)) "" else conditionMessage(error), stringsAsFactors = FALSE)
}

# Render the saved cross-validation result without fitting models or reading raw data.
# Args: run_dir character(1), an existing completed run directory containing
#   complete.rds and fold_manifest.csv, predictions.csv, model_scores.csv,
#   session_scores.csv, contrasts.csv and available diagnostics.csv. TTS/residual/RMSE units are choices, nrew is previous rewarded
#   trials, and block_ix is the original within-session block index.
# Returns data.frame with one row per PNG: figure_id, path, source_path,
#   caption_path, status, message. figure_dir overrides the new figures subfolder.
plot_tts_cv <- function(run_dir, figure_dir = NULL) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required for TTS CV figures.", call. = FALSE)
  if (!is.character(run_dir) || length(run_dir) != 1L || is.na(run_dir) || !nzchar(run_dir) || !dir.exists(run_dir)) {
    stop("run_dir must be an existing directory path.", call. = FALSE)
  }
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  if (!file.exists(file.path(run_dir, "complete.rds"))) stop("Run is missing complete.rds.", call. = FALSE)
  manifest <- read_tts_cv_report_table(run_dir, "fold_manifest")
  predictions <- read_tts_cv_report_table(run_dir, "predictions",
    c(observed_tts = "numeric", predicted_tts = "numeric", residual = "numeric", squared_error = "numeric"))
  model_scores <- read_tts_cv_report_table(run_dir, "model_scores")
  session_scores <- read_tts_cv_report_table(run_dir, "session_scores")
  contrasts <- read_tts_cv_report_table(run_dir, "contrasts")
  diagnostics <- if (file.exists(file.path(run_dir, "diagnostics.csv"))) read_tts_cv_report_table(run_dir, "diagnostics")
  if (!all(c("block_ix", "mouse", "session") %in% names(manifest))) stop("fold_manifest.csv has an unexpected schema.", call. = FALSE)
  if (!all(c("model_id", "rmse_equal_session", "rmse_pooled_blocks", "rmse_equal_mouse", "status", "n_expected", "n_scored") %in% names(model_scores))) {
    stop("model_scores.csv has an unexpected schema.", call. = FALSE)
  }

  # Extend the report from saved out-of-fold predictions while preserving the run's contrast table.
  additional <- data.frame(reference = "M2", candidate = c("M4", "M7"))
  saved_pairs <- paste(contrasts$reference_model, contrasts$candidate_model)
  additional <- additional[!paste(additional$reference, additional$candidate) %in% saved_pairs, , drop = FALSE]
  if (nrow(additional)) {
    supplemental <- score_tts_cv(predictions, manifest, comparisons = additional)$contrasts
    contrasts <- rbind(contrasts, supplemental)
  }

  output_dir <- figure_dir
  if (is.null(output_dir)) output_dir <- create_tts_cv_figure_directory(run_dir) else
    dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  outputs <- list()
  cohort_caption <- sprintf("%d held-out blocks across %d sessions and %d mice.", nrow(manifest),
    length(unique(manifest$session)), length(unique(manifest$mouse)))
  fold_notes <- tts_cv_fold_notes(diagnostics, model_scores)
  noted <- nzchar(fold_notes)
  diagnostics_caption <- if (any(noted)) paste(sprintf("%s (%d/%d blocks) %s",
    model_scores$model_id[noted], model_scores$n_scored[noted], model_scores$n_expected[noted], fold_notes[noted]),
    collapse = " ")
  common_count <- tts_cv_common_block_count(model_scores)
  weightings <- c("equal_session", "pooled_blocks", "equal_mouse")
  rmse_data <- do.call(rbind, lapply(weightings, function(weighting) {
    data.frame(model_id = model_scores$model_id,
      weighting = weighting,
      rmse = model_scores[[paste0("rmse_", weighting)]],
      status = model_scores$status, n_expected = model_scores$n_expected,
      n_scored = model_scores$n_scored, stringsAsFactors = FALSE)
  }))
  rmse_data$weighting_label <- factor(rmse_data$weighting,
    levels = c("equal_session", "pooled_blocks", "equal_mouse"),
    labels = c("Equal session", "Pooled blocks", "Equal mouse"))
  rmse_data$display_model <- factor(rmse_data$model_id, levels = rev(unique(rmse_data$model_id)))
  rmse_plot <- ggplot2::ggplot(rmse_data, ggplot2::aes(x = rmse, y = display_model, color = status)) +
    ggplot2::geom_point(size = 3, na.rm = TRUE) +
    ggplot2::facet_wrap(~weighting_label, scales = "free_x") +
    ggplot2::labs(title = "Held-out TTS prediction error", x = "RMSE (choices)", y = "Candidate model", color = "Coverage")
  common_caption <- NULL
  if (!is.na(common_count)) {
    common_caption <- sprintf("Common-block RMSE compares the same %d of %d held-out blocks across candidates with scores.",
                              common_count, nrow(manifest))
    if (common_count > 0L) {
      common_data <- rmse_data
      common_data$rmse <- unlist(model_scores[paste0("rmse_common_", weightings)], use.names = FALSE)
      rmse_plot <- rmse_plot +
        ggplot2::geom_point(data = common_data, ggplot2::aes(x = rmse, y = display_model, shape = "Common blocks"),
                            inherit.aes = FALSE, color = "#A65326", size = 4, na.rm = TRUE) +
        ggplot2::scale_shape_manual(name = NULL, values = c("Common blocks" = 1))
    }
  }
  incomplete <- unique(model_scores$model_id[model_scores$status != "complete"])
  zero_scores <- model_scores$model_id[model_scores$n_scored == 0L]
  rmse_caption <- paste(cohort_caption,
    "Equal-session, pooled-block, and equal-mouse RMSE weightings come from the saved score table.",
    if (length(incomplete)) paste0("Primary RMSE is unavailable for ", paste(incomplete, collapse = ", "), " because coverage is incomplete.") else
      "All candidates scored every held-out block.",
    common_caption, if (length(zero_scores)) paste0("No scored blocks for ", paste(zero_scores, collapse = ", "), "."),
    diagnostics_caption)
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(rmse_plot, rmse_data, "rmse_weightings", rmse_caption,
    output_dir, source_data = model_scores, source_suffix = "model_scores_source")

  session_rmse <- tts_cv_session_rmse_data(session_scores)
  session_plot <- ggplot2::ggplot(session_rmse$points, ggplot2::aes(x = model_id, y = rmse)) +
    ggplot2::geom_point(color = "#557682", alpha = 0.33, size = 1.4,
      position = ggplot2::position_jitter(width = 0.19, height = 0, seed = 0)) +
    ggplot2::geom_errorbar(data = session_rmse$quartiles, inherit.aes = FALSE,
      ggplot2::aes(x = model_id, ymin = q1, ymax = q3), width = 0.16, linewidth = 1, color = "#183645") +
    ggplot2::geom_point(data = session_rmse$quartiles, ggplot2::aes(y = median), size = 3, color = "#183645") +
    ggplot2::scale_x_discrete(drop = FALSE) +
    ggplot2::labs(title = "Held-out RMSE by session", x = "Candidate model", y = "Session RMSE (choices)")
  session_caption <- paste(cohort_caption, "Each dot is one session with complete coverage for that model.",
    "Dark points mark medians. Bars span the 25th to 75th percentiles across sessions.",
    paste0("Complete sessions by model: ", paste(sprintf("%s %d", model_scores$model_id,
      as.integer(table(session_rmse$points$model_id)[model_scores$model_id])), collapse = ", "), "."),
    diagnostics_caption)
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(session_plot, session_rmse$points,
    "session_rmse_by_model", session_caption, output_dir)

  gain_data <- tts_cv_paired_gain_data(contrasts)
  gain_data <- gain_data[gain_data$status == "complete" & is.finite(gain_data$gain_mse), , drop = FALSE]
  gain_data$scope <- factor(gain_data$scope, levels = c("session", "mouse", "cohort"))
  gain_plot <- ggplot2::ggplot(gain_data, ggplot2::aes(x = gain_mse, y = scope, color = scope)) +
    ggplot2::geom_vline(xintercept = 0, color = "gray50", linetype = "dashed") +
    ggplot2::geom_point(position = ggplot2::position_jitter(width = 0, height = 0.12, seed = 0), alpha = 0.65, size = 2) +
    ggplot2::facet_wrap(~comparison, scales = "free_x") +
    ggplot2::labs(title = "Paired held-out prediction gains",
      x = "Reference MSE \u2212 candidate MSE (choices\u00b2)", y = NULL) +
    ggplot2::guides(color = "none")
  gain_caption <- paste(cohort_caption, "Positive values favor the candidate. Negative values favor the reference.",
    "Cohort points weight sessions equally. Session and mouse points show the paired distributions. X-axis scales vary by comparison.")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(gain_plot, gain_data, "paired_gains_session_mouse", gain_caption,
    output_dir, source_data = contrasts, source_suffix = "contrasts_source")

  residuals <- tts_cv_residual_data(predictions)
  residual_caption <- paste(cohort_caption, "Held-out residual = observed minus predicted TTS (choices), by original within-session block index.",
    "Each point is an available held-out prediction. Training folds overlap.")
  residual_plot <- ggplot2::ggplot(residuals, ggplot2::aes(x = block_ix, y = residual, color = side)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray50") + ggplot2::geom_point(alpha = 0.32, size = 0.8) +
    ggplot2::facet_wrap(~model_id, scales = "free_y") +
    ggplot2::labs(title = "Held-out residuals in original block order", x = "Original within-session block index", y = "Residual (choices)", color = "Block side")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(residual_plot, residuals, "heldout_residuals_block_order", residual_caption, output_dir)

  reward_plot <- ggplot2::ggplot(residuals, ggplot2::aes(x = nrew, y = residual, color = side)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray50") + ggplot2::geom_point(alpha = 0.35, size = 0.9) +
    ggplot2::facet_wrap(~model_id, scales = "free_y") +
    ggplot2::labs(title = "Held-out residuals by previous rewards", x = "Previous rewarded trials", y = "Residual (choices)", color = "Block side")
  reward_caption <- paste(cohort_caption,
    "Held-out residual = observed minus predicted TTS (choices), against the number of previous rewarded trials.",
    "Color indicates correct block side.")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(reward_plot, residuals, "heldout_residuals_previous_rewards", reward_caption, output_dir)

  side_data <- residuals
  side_data$side <- factor(side_data$side, levels = c("right", "left"))
  side_plot <- ggplot2::ggplot(side_data, ggplot2::aes(x = side, y = residual, color = side)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray50") + ggplot2::geom_point(alpha = 0.28, size = 0.8,
      position = ggplot2::position_jitter(width = 0.15, height = 0, seed = 0)) +
    ggplot2::facet_wrap(~model_id, scales = "free_y") +
    ggplot2::labs(title = "Held-out residuals by block side", x = "Block side (right is reference)", y = "Residual (choices)", color = "Block side")
  side_caption <- paste(cohort_caption,
    "Held-out residual = observed minus predicted TTS (choices), separated by correct block side.",
    "Right is the fixed-effect reference level.")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(side_plot, side_data, "heldout_residuals_side", side_caption, output_dir)

  latency <- tts_cv_latency_gain_data(predictions, contrasts)
  latency_plot <- ggplot2::ggplot(latency, ggplot2::aes(x = observed_tts, y = gain_mse)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray50", linetype = "dashed") +
    ggplot2::geom_point(alpha = 0.3, size = 0.8) + ggplot2::facet_wrap(~comparison, scales = "free_y") +
    ggplot2::labs(title = "Contribution of long-latency blocks to paired gains", x = "Observed held-out TTS (choices)",
      y = "Squared error improvement (choices squared)")
  latency_caption <- paste(cohort_caption,
    "Each point is the reference model's squared error minus the candidate's on the same held-out block.",
    "Positive values favor the candidate. Observed TTS on the x-axis identifies long-latency blocks.")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(latency_plot, latency, "paired_gains_by_observed_tts", latency_caption, output_dir)

  cumulative <- tts_cv_m3_m2_cumulative_data(latency, manifest)
  cumulative_plot <- ggplot2::ggplot(cumulative, ggplot2::aes(x = observed_tts, y = cumulative_mse)) +
    ggplot2::geom_hline(yintercept = 0, color = "gray50", linetype = "dashed") +
    ggplot2::geom_step(color = "#185A76", linewidth = 1.1) +
    ggplot2::geom_point(data = tail(cumulative, 1L), color = "#185A76", size = 3) +
    ggplot2::labs(title = "How long TTS contributes to M3 vs M2",
      x = "Maximum observed TTS included (choices)",
      y = "Cumulative M3 \u2212 M2 MSE (choices\u00b2)")
  cumulative_caption <- paste(cohort_caption,
    "Each step adds the squared-error differences for blocks at that observed TTS, keeping the original equal-session weights.",
    "Positive values favor M2. The final point is the full-cohort contrast. All predictions come from the original fits.")
  outputs[[length(outputs) + 1L]] <- write_tts_cv_figure(cumulative_plot, cumulative,
    "m3_m2_cumulative_gain", cumulative_caption, output_dir)

  manifest_out <- do.call(rbind, outputs)
  utils::write.csv(manifest_out, file.path(output_dir, "figure_manifest.csv"), row.names = FALSE)
  manifest_out
}

# CLI boundary for rendering from a completed saved run.
# Args: command line must contain --run-dir PATH. Returns manifest invisibly.
main_tts_cv_plot <- function() {
  arguments <- commandArgs(TRUE)
  if (length(arguments) != 2L || arguments[1] != "--run-dir") stop("Usage: Rscript plot_tts_cv.R --run-dir PATH", call. = FALSE)
  manifest <- plot_tts_cv(arguments[2])
  print(manifest)
  invisible(manifest)
}

if (sys.nframe() == 0L) main_tts_cv_plot()
