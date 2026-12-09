# Acceptance tests for the saved-table TTS criterion report.

# Return the absolute src/Rcode directory from this Rscript invocation.
# Input: none. Output: character(1) filesystem path.
get_tts_criterion_report_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Construct keyed synthetic fit rows with known side-specific straight lines.
# Input: session IDs character(3). Returns features, paired features, support,
# session index, and per-session results. Coefficients/predictions use choices;
# nrew is prior rewarded trials and slope unit is choices per rewarded trial.
make_tts_criterion_report_fixture <- function(sessions = paste0("mouse_a_session_", 1:3)) {
  mice <- paste0("mouse_", seq_along(sessions))
  penalties <- c("lambda.min", "lambda.1se")
  formulas <- c("rewards_plus_side", "rewards_x_side")
  avg_slopes <- list(
    lambda.min = list(additive = c(0.2, 0.4, 0.8), interaction = c(0.7, 0.6, 0.2)),
    lambda.1se = list(additive = c(0.3, 0.6, 0.9), interaction = c(0.8, 0.3, 0.4)))
  feature_rows <- list()
  session_results <- vector("list", length(sessions))
  for (session_index in seq_along(sessions)) {
    session <- sessions[session_index]
    mouse <- mice[session_index]
    blocks <- data.frame(row_id = paste0(session, "::", seq_len(8)), mouse = mouse,
      session = session, block_ix = c(1, 2, 4, 7, 8, 10, 11, 14),
      tts = c(8, 10, 12, 14, 11, 13, 15, 17),
      nrew = c(0, 1, 1, 1, 2, 2, 3, 3),
      side = rep(c("right", "left"), 4), fold_id = rep(1:4, each = 2))
    predictions <- list()
    for (penalty in penalties) {
      for (formula in formulas) {
        key <- if (formula == "rewards_plus_side") "additive" else "interaction"
        average_slope <- avg_slopes[[penalty]][[key]][session_index]
        right_slope <- if (formula == "rewards_plus_side") average_slope else average_slope - 0.15
        left_slope <- if (formula == "rewards_plus_side") average_slope else average_slope + 0.15
        intercept <- 5 + session_index + if (penalty == "lambda.1se") 0.5 else 0
        side_offset <- 1 + 0.25 * session_index
        interaction_delta <- left_slope - right_slope
        feature_rows[[length(feature_rows) + 1L]] <- data.frame(
          mouse = mouse, session = session, model_formula = formula, lambda_choice = penalty,
          lambda_value = if (penalty == "lambda.min") 0.01 else 0.1, status = "ok", reason = "",
          coefficient_intercept = intercept, coefficient_prev_n_rewarded = right_slope,
          coefficient_block_side_left = side_offset,
          coefficient_prev_n_rewarded_block_side_left = if (formula == "rewards_x_side") interaction_delta else 0,
          right_intercept = intercept, left_intercept = intercept + side_offset,
          average_intercept = intercept + side_offset / 2,
          right_reward_slope = right_slope, left_reward_slope = left_slope,
          average_reward_slope = (right_slope + left_slope) / 2,
          residual_sd = 0.4 + session_index / 10,
          right_n_blocks = 4L, left_n_blocks = 4L, right_n_zero = 1L, left_n_zero = 0L,
          right_min_nrew = 0, right_max_nrew = 3, left_min_nrew = 1, left_max_nrew = 3,
          right_intercept_extrapolated = FALSE, left_intercept_extrapolated = TRUE,
          n_valid_blocks = nrow(blocks), slope_pass = abs(average_slope) < 0.5,
          slope_pass_with_large_side = abs(average_slope) < 0.5 && max(abs(c(right_slope, left_slope))) >= 0.5,
          large_slope_side = if (abs(average_slope) < 0.5 && max(abs(c(right_slope, left_slope))) >= 0.5) "left" else NA_character_,
          stringsAsFactors = FALSE)
        is_left <- blocks$side == "left"
        fitted <- intercept + right_slope * blocks$nrew + side_offset * is_left +
          interaction_delta * blocks$nrew * is_left
        predictions[[length(predictions) + 1L]] <- data.frame(
          row_id = blocks$row_id, mouse = mouse, session = session, block_ix = blocks$block_ix,
          tts = blocks$tts, nrew = blocks$nrew, side = blocks$side, fold_id = blocks$fold_id,
          model_formula = formula, lambda_choice = penalty,
          predicted_tts = fitted, residual = blocks$tts - fitted)
      }
    }
    session_results[[session_index]] <- list(blocks = blocks, features = do.call(rbind,
      feature_rows[(length(feature_rows) - 3L):length(feature_rows)]), predictions = do.call(rbind, predictions),
      meta = list(units = c(tts = "choices", nrew = "previous rewarded trials")))
  }
  features <- do.call(rbind, feature_rows)
  paired_rows <- list()
  for (session in sessions) for (penalty in penalties) {
    pair <- features[features$session == session & features$lambda_choice == penalty, ]
    additive <- pair[pair$model_formula == "rewards_plus_side", ]
    interaction <- pair[pair$model_formula == "rewards_x_side", ]
    paired_rows[[length(paired_rows) + 1L]] <- data.frame(
      mouse = additive$mouse, session = session, lambda_choice = penalty,
      status_additive = "ok", status_interaction = "ok",
      average_reward_slope_additive = additive$average_reward_slope,
      average_reward_slope_interaction = interaction$average_reward_slope,
      delta_average_reward_slope = interaction$average_reward_slope - additive$average_reward_slope,
      average_intercept_additive = additive$average_intercept,
      average_intercept_interaction = interaction$average_intercept,
      delta_average_intercept = interaction$average_intercept - additive$average_intercept,
      residual_sd_additive = additive$residual_sd, residual_sd_interaction = interaction$residual_sd,
      delta_residual_sd = interaction$residual_sd - additive$residual_sd,
      slope_pass_additive = additive$slope_pass, slope_pass_interaction = interaction$slope_pass,
      slope_pass_changed = additive$slope_pass != interaction$slope_pass)
  }
  support <- data.frame(mouse = mice, session = sessions, n_eligible = 8L,
    right_n_blocks = 4L, left_n_blocks = 4L, right_min_nrew = 0, right_max_nrew = 3,
    left_min_nrew = 1, left_max_nrew = 3, right_n_zero = 1L, left_n_zero = 0L)
  list(features = features, paired_features = do.call(rbind, paired_rows), session_support = support,
       session_results = session_results)
}

# Save the synthetic report contract without invoking any fitting code.
# Input: scratch root character path and fixture list from the constructor.
# Returns the run directory with saved tables, marker and per-session result RDSs.
write_tts_criterion_report_fixture <- function(root, fixture) {
  run_dir <- file.path(root, "criterion_report_fixture")
  dir.create(run_dir, recursive = TRUE)
  result_paths <- character(nrow(fixture$session_support))
  for (index in seq_along(fixture$session_results)) {
    result_dir <- file.path(run_dir, "session_results", fixture$session_support$session[index])
    dir.create(result_dir, recursive = TRUE)
    result_path <- file.path(result_dir, "result.rds")
    saveRDS(fixture$session_results[[index]], result_path)
    result_paths[index] <- normalizePath(result_path, mustWork = TRUE)
  }
  session_results <- fixture$session_support[c("mouse", "session")]
  session_results$result_path <- result_paths
  utils::write.csv(fixture$features, file.path(run_dir, "features.csv"), row.names = FALSE)
  utils::write.csv(fixture$paired_features, file.path(run_dir, "paired_features.csv"), row.names = FALSE)
  utils::write.csv(fixture$session_support, file.path(run_dir, "session_support.csv"), row.names = FALSE)
  utils::write.csv(session_results, file.path(run_dir, "session_results.csv"), row.names = FALSE)
  saveRDS(list(generator = "synthetic C3 fixture", units = c(tts = "choices")), file.path(run_dir, "metadata.rds"))
  saveRDS(list(fixture = TRUE), file.path(run_dir, "complete.rds"))
  normalizePath(run_dir, mustWork = TRUE)
}

# Check cohort paired data, shared axes, ranking, crossings, and summary scopes.
# Args: report_dir character(1) returned by plot_tts_criterion(). Returns
# invisible TRUE after verifying source values and required report artifacts.
check_tts_criterion_paired_report <- function(report_dir, fixture) {
  paired_png <- file.path(report_dir, "paired_features.png")
  data_path <- file.path(report_dir, "paired_plot_data.csv")
  limits_path <- file.path(report_dir, "paired_feature_limits.csv")
  ranking_path <- file.path(report_dir, "ranked_absolute_deltas.csv")
  crossings_path <- file.path(report_dir, "slope_condition_crossings.csv")
  summary_path <- file.path(report_dir, "slope_condition_summary.csv")
  stopifnot(all(file.exists(c(paired_png, data_path, limits_path, ranking_path, crossings_path, summary_path))))
  plot_data <- utils::read.csv(data_path, check.names = FALSE, stringsAsFactors = FALSE)
  limits <- utils::read.csv(limits_path, check.names = FALSE, stringsAsFactors = FALSE)
  ranking <- utils::read.csv(ranking_path, check.names = FALSE, stringsAsFactors = FALSE)
  crossings <- utils::read.csv(crossings_path, check.names = FALSE, stringsAsFactors = FALSE)
  summary <- utils::read.csv(summary_path, check.names = FALSE, stringsAsFactors = FALSE)
  stopifnot(all(c("mouse", "session", "feature", "lambda_choice", "additive", "interaction",
                  "delta", "paired_n", "unavailable_n", "x_min", "x_max", "y_min", "y_max") %in% names(plot_data)),
            nrow(plot_data) == 18L, all(c("B", "A", "S") %in% plot_data$feature),
            all(c("lambda.min", "lambda.1se") %in% plot_data$lambda_choice),
            all(is.finite(plot_data$additive)), all(is.finite(plot_data$interaction)),
            isTRUE(all.equal(plot_data$delta, plot_data$interaction - plot_data$additive)))
  stopifnot(all(c("feature", "x_min", "x_max", "y_min", "y_max", "identity_y") %in% names(limits)),
            all(limits$x_min == limits$y_min), all(limits$x_max == limits$y_max),
            all(limits$identity_y == 1), all(limits$feature %in% c("B", "A", "S")))
  slope_guides <- limits[limits$feature == "B", ]
  stopifnot(all(c("guide_lower", "guide_upper") %in% names(slope_guides)),
            all(slope_guides$guide_lower == -0.5), all(slope_guides$guide_upper == 0.5))
  expected <- fixture$paired_features
  for (row in seq_len(nrow(expected))) {
    observed <- plot_data[plot_data$session == expected$session[row] &
      plot_data$lambda_choice == expected$lambda_choice[row] & plot_data$feature == "B", ]
    stopifnot(nrow(observed) == 1L,
      isTRUE(all.equal(observed$additive, expected$average_reward_slope_additive[row])),
      isTRUE(all.equal(observed$interaction, expected$average_reward_slope_interaction[row])))
  }
  stopifnot(all(c("feature", "lambda_choice", "session", "abs_delta") %in% names(ranking)),
            all(ranking$abs_delta >= 0), nrow(ranking) == 18L)
  stopifnot(all(c("across_formulas", "across_penalties") %in% summary$comparison_scope),
            all(c("feature", "lambda_choice", "session") %in% names(crossings)))
  invisible(TRUE)
}

# Exercise sourceable report and CLI on saved synthetic tables only.
# Input: none. Returns invisible TRUE; any acceptance failure stops Rscript.
test_tts_criterion_saved_report <- function() {
  root <- get_tts_criterion_report_test_root()
  report_script <- file.path(root, "plot_tts_criterion.R")
  stopifnot(file.exists(report_script))
  source(report_script, local = .GlobalEnv)
  scratch_parent <- file.path(dirname(dirname(root)), "data")
  dir.create(scratch_parent, showWarnings = FALSE)
  scratch_root <- tempfile("tts_criterion_report_test_", tmpdir = scratch_parent)
  dir.create(scratch_root)
  on.exit(unlink(scratch_root, recursive = TRUE), add = TRUE)
  run_dir <- write_tts_criterion_report_fixture(scratch_root, make_tts_criterion_report_fixture())
  source_paths <- c("features.csv", "paired_features.csv", "session_support.csv", "session_results.csv",
                    "metadata.rds", "complete.rds")
  source_hashes <- tools::md5sum(file.path(run_dir, source_paths))
  report_dir <- plot_tts_criterion(run_dir)
  stopifnot(is.character(report_dir), length(report_dir) == 1L, dir.exists(report_dir),
            identical(report_dir, normalizePath(report_dir, mustWork = TRUE)))
  check_tts_criterion_paired_report(report_dir, make_tts_criterion_report_fixture())

  session_report <- plot_tts_criterion(run_dir, session_id = "mouse_a_session_1")
  session_png <- file.path(session_report, "session_fits_mouse_a_session_1.png")
  session_data_path <- file.path(session_report, "session_plot_data.csv")
  stopifnot(file.exists(session_png), file.exists(session_data_path))
  session_data <- utils::read.csv(session_data_path, check.names = FALSE, stringsAsFactors = FALSE)
  stopifnot(all(c("row_type", "model_formula", "lambda_choice", "side", "nrew", "predicted_tts",
                  "row_id", "session", "mouse") %in% names(session_data)),
            all(c("block", "fit_line") %in% session_data$row_type))
  lines <- session_data[session_data$row_type == "fit_line", ]
  blocks <- session_data[session_data$row_type == "block", ]
  stopifnot(all(lines$nrew >= 0), all(lines$nrew <= 3), all(unique(lines$side) %in% c("right", "left")))
  for (index in seq_len(nrow(lines))) {
    feature <- make_tts_criterion_report_fixture()$features
    feature <- feature[feature$session == "mouse_a_session_1" &
      feature$model_formula == lines$model_formula[index] & feature$lambda_choice == lines$lambda_choice[index], ]
    left <- lines$side[index] == "left"
    expected <- feature$coefficient_intercept + feature$coefficient_prev_n_rewarded * lines$nrew[index] +
      feature$coefficient_block_side_left * left +
      feature$coefficient_prev_n_rewarded_block_side_left * lines$nrew[index] * left
    stopifnot(nrow(feature) == 1L, isTRUE(all.equal(lines$predicted_tts[index], expected)))
  }
  for (formula in unique(blocks$model_formula)) for (penalty in unique(blocks$lambda_choice)) {
    selected <- blocks[blocks$model_formula == formula & blocks$lambda_choice == penalty, ]
    for (side in c("right", "left")) {
      observed <- make_tts_criterion_report_fixture()$session_results[[1]]$blocks
      range <- range(observed$nrew[observed$side == side])
      line <- lines[lines$model_formula == formula & lines$lambda_choice == penalty & lines$side == side, ]
      stopifnot(identical(as.numeric(sort(unique(line$nrew))), as.numeric(range)), nrow(selected) == 8L)
    }
  }
  stopifnot(identical(source_hashes, tools::md5sum(file.path(run_dir, source_paths))))

  cli <- system2(file.path(R.home("bin"), "Rscript"),
    c(shQuote(report_script), "--run-dir", shQuote(run_dir), "--session-id", shQuote("mouse_a_session_1")),
    stdout = TRUE, stderr = TRUE)
  cli_status <- attr(cli, "status")
  if (is.null(cli_status)) cli_status <- 0L
  stopifnot(cli_status == 0L)

  # A requested raw-session inspection remains available when both fits are skipped.
  unavailable_root <- file.path(scratch_root, "unavailable")
  fixture <- make_tts_criterion_report_fixture()
  focus <- fixture$session_results[[1L]]
  focus$blocks$tts <- rep(9, nrow(focus$blocks))
  focus$features$status <- "constant_response"
  focus$features$reason <- "TTS does not vary."
  focus$features$slope_pass <- NA
  focus$predictions <- focus$predictions[FALSE, ]
  fixture$session_results[[1L]] <- focus
  selected <- fixture$features$session == "mouse_a_session_1"
  fixture$features[selected, ] <- focus$features
  pair_selected <- fixture$paired_features$session == "mouse_a_session_1"
  fixture$paired_features[pair_selected, c("status_additive", "status_interaction")] <- "constant_response"
  unavailable_run <- write_tts_criterion_report_fixture(unavailable_root, fixture)
  unavailable_report <- plot_tts_criterion(unavailable_run, session_id = "mouse_a_session_1")
  unavailable_data <- utils::read.csv(file.path(unavailable_report, "session_plot_data.csv"))
  stopifnot(file.exists(file.path(unavailable_report, "session_fits_mouse_a_session_1.png")),
            setequal(unavailable_data$row_id, focus$blocks$row_id), all(unavailable_data$row_type == "block"))

  focus$blocks <- focus$blocks[FALSE, ]
  focus$features$status <- "insufficient_blocks"
  focus$features$n_valid_blocks <- 0L
  fixture$session_results[[1L]] <- focus
  empty_run <- write_tts_criterion_report_fixture(file.path(scratch_root, "empty"), fixture)
  empty_report <- plot_tts_criterion(empty_run, session_id = "mouse_a_session_1")
  empty_data <- utils::read.csv(file.path(empty_report, "session_plot_data.csv"))
  stopifnot(file.exists(file.path(empty_report, "session_fits_mouse_a_session_1.png")),
            nrow(empty_data) == 0L, "row_id" %in% names(empty_data))
  invisible(TRUE)
}

test_tts_criterion_saved_report()
