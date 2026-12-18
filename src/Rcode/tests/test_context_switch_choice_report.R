# Acceptance tests for plots from saved context-switch choice summaries.

# Return the absolute src/Rcode directory for this Rscript invocation.
# Input: none. Output: character(1) filesystem path.
get_context_switch_choice_report_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Build a two-mouse synthetic B2 result with unequal group support.
# Input: inference_ready logical(1) adds support at all four tested positions.
# Returns named list of mouse estimates, cohort estimates and paired
# mouse estimates; means/SDs are proportions, paired differences are percentage
# points, and positions are dimensionless choice indices.
make_context_switch_choice_report_fixture <- function(inference_ready = FALSE) {
  mice <- c("mouse_A", "mouse_B")
  labels <- c("criterion-met", "criterion-unmet")
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  positions <- list(switch_persistence = 1:4, post_first_correct_accuracy = 0:4)
  measure_values <- list(
    switch_persistence = list(
      choice_probability = list(
        mouse_A = list(`criterion-met` = c(.80, .60, .40, .50), `criterion-unmet` = c(.40, .25, .10, .10)),
        mouse_B = list(`criterion-met` = c(.70, .50, .40, .60), `criterion-unmet` = c(.30, .20, .20, NA_real_))),
      retention = list(
        mouse_A = list(`criterion-met` = c(1, .70, .50, .25), `criterion-unmet` = c(1, .60, .30, .10)),
        mouse_B = list(`criterion-met` = c(1, .60, .40, .20), `criterion-unmet` = c(1, .50, .20, 0)))),
    post_first_correct_accuracy = list(
      choice_probability = list(
        mouse_A = list(`criterion-met` = c(1, .90, .75, .70, .60), `criterion-unmet` = c(1, .80, .60, .50, NA_real_)),
        mouse_B = list(`criterion-met` = c(1, .85, .70, .65, .55), `criterion-unmet` = c(1, .75, .55, .45, NA_real_))))
  )
  if (inference_ready) {
    measure_values$switch_persistence$choice_probability$mouse_B$`criterion-unmet`[4L] <- .25
    accuracy <- list(`criterion-met` = c(1, .875, .75, .625, .75), `criterion-unmet` = c(1, .625, .5, .375, .5))
    measure_values$post_first_correct_accuracy$choice_probability <- list(mouse_A = accuracy, mouse_B = accuracy)
  }
  rows <- list()
  for (mouse in mice) for (label in labels) for (outcome in outcomes) {
    measures <- names(measure_values[[outcome]])
    for (measure in measures) for (position in positions[[outcome]]) {
      values <- measure_values[[outcome]][[measure]][[mouse]][[label]]
      value_index <- match(position, positions[[outcome]])
      mean_value <- values[value_index]
      n_sessions <- if (mouse == "mouse_A") 2L else 1L
      if (!inference_ready && outcome == "switch_persistence" && measure == "choice_probability" &&
          label == "criterion-unmet" && position == 4L) n_sessions <- if (mouse == "mouse_A") 1L else 0L
      if (!is.finite(mean_value)) n_sessions <- 0L
      blocks <- if (is.finite(mean_value)) 10L * n_sessions else 0L
      starting_blocks <- if (measure == "retention" && is.finite(mean_value)) 10L * n_sessions else NA_integer_
      remaining_blocks <- if (measure == "retention" && is.finite(mean_value)) as.integer(round(mean_value * starting_blocks)) else NA_integer_
      rows[[length(rows) + 1L]] <- data.frame(mouse = mouse, label = label,
        outcome = outcome, stratum = "combined", position = as.integer(position), measure = measure,
        rule_id = "fitted_primary", rule_version = "1", mean = mean_value,
        sd = if (n_sessions >= 2L && is.finite(mean_value)) 0.08 else NA_real_,
        n_sessions = n_sessions, blocks = blocks, starting_blocks = starting_blocks,
        remaining_blocks = remaining_blocks, stringsAsFactors = FALSE)
    }
  }
  mouse_estimates <- do.call(rbind, rows)
  cohort_rows <- list()
  keys <- c("label", "outcome", "stratum", "position", "measure", "rule_id", "rule_version")
  # The fixture has exactly one cohort point with only mouse_A paired, and a
  # separate choice with neither mouse paired. Retention keeps both mice.
  for (indices in split(seq_len(nrow(mouse_estimates)), interaction(mouse_estimates[keys], drop = TRUE, lex.order = TRUE))) {
    cell <- mouse_estimates[indices, , drop = FALSE]
    if (!inference_ready && cell$position[1L] == 4L && cell$measure[1L] == "choice_probability") {
      cell <- if (cell$outcome[1L] == "switch_persistence") cell[cell$mouse == "mouse_A", ] else cell[FALSE, ]
    }
    values <- cell$mean[is.finite(cell$mean)]
    cohort_rows[[length(cohort_rows) + 1L]] <- data.frame(
      mouse_estimates[indices[1L], keys, drop = FALSE], mean = if (length(values)) mean(values) else NA_real_,
      sd = if (length(values) >= 2L) stats::sd(values) else NA_real_, n_mice = length(values),
      mice = paste(cell$mouse[is.finite(cell$mean)], collapse = ";"),
      n_sessions = sum(cell$n_sessions[is.finite(cell$mean)]), blocks = sum(cell$blocks[is.finite(cell$mean)]),
      starting_blocks = sum(cell$starting_blocks[is.finite(cell$mean)], na.rm = TRUE),
      remaining_blocks = sum(cell$remaining_blocks[is.finite(cell$mean)], na.rm = TRUE),
      stringsAsFactors = FALSE)
  }
  cohort_estimates <- do.call(rbind, cohort_rows)
  met <- mouse_estimates[mouse_estimates$label == "criterion-met", , drop = FALSE]
  unmet <- mouse_estimates[mouse_estimates$label == "criterion-unmet", , drop = FALSE]
  pair_keys <- c("mouse", "rule_id", "rule_version", "outcome", "stratum", "position", "measure")
  paired <- merge(met[c(pair_keys, "mean")], unmet[c(pair_keys, "mean")], by = pair_keys,
    suffixes = c("_met", "_unmet"), sort = FALSE)
  paired$paired <- is.finite(paired$mean_met) & is.finite(paired$mean_unmet)
  paired$difference_pp <- 100 * (paired$mean_met - paired$mean_unmet)
  paired_mouse_estimates <- paired[paired$paired, , drop = FALSE]
  list(mouse_estimates = mouse_estimates, cohort_estimates = cohort_estimates,
       paired_mouse_estimates = paired_mouse_estimates)
}

# Write the four saved input artifacts expected by the report entry point.
# Args: root character(1) scratch directory and fixture above. Returns absolute
# run directory with small synthetic source tables and completion metadata.
write_context_switch_choice_report_fixture <- function(root, fixture) {
  run_dir <- file.path(root, paste0("choice_run_", format(Sys.time(), "%H%M%S")))
  dir.create(run_dir, recursive = TRUE)
  dir.create(file.path(run_dir, "figures"))
  saveRDS(fixture$mouse_estimates, file.path(run_dir, "mouse_estimates.rds"))
  utils::write.csv(fixture$cohort_estimates, file.path(run_dir, "cohort_estimates.csv"), row.names = FALSE)
  utils::write.csv(fixture$paired_mouse_estimates, file.path(run_dir, "paired_mouse_estimates.csv"), row.names = FALSE)
  metadata <- list(generator = "synthetic B3 fixture", rule_id = "fitted_primary", rule_version = "1",
    rule_definition = "Synthetic criterion met/unmet classification.",
    units = c(probability = "proportion", difference = "percentage points"),
    membership_counts = c(`criterion-met` = 2L, `criterion-unmet` = 2L),
    source_run = "synthetic test only", scope = "cohort")
  saveRDS(metadata, file.path(run_dir, "metadata.rds"))
  saveRDS(list(fixture = TRUE), file.path(run_dir, "complete.rds"))
  normalizePath(run_dir, mustWork = TRUE)
}

# Args: runner environment, a test-owned legacy-shaped run path and scope type.
# Returns the actual inference data.frame from canonical mouse estimates and
# marks this fixture as a v2 run with verified report-input digests.
write_context_switch_choice_v2_report <- function(module, run_dir, scope_type) {
  estimates_path <- file.path(run_dir, "mouse_estimates.rds")
  inference <- module$infer_context_switch_choices(estimates_path)$inference
  utils::write.csv(inference, file.path(run_dir, "inference.csv"), row.names = FALSE, na = "")
  metadata <- readRDS(file.path(run_dir, "metadata.rds"))
  metadata$version <- "context_switch_choice_comparison_v2"
  metadata$scope <- list(type = scope_type)
  metadata$r_version <- R.version.string
  metadata$cache_key <- list(version = metadata$version, r_version = metadata$r_version, scope = metadata$scope)
  saveRDS(metadata, file.path(run_dir, "metadata.rds"))
  paths <- c("metadata.rds", "mouse_estimates.rds", "cohort_estimates.csv", "paired_mouse_estimates.csv", "inference.csv")
  saveRDS(list(cache_key = metadata$cache_key, output_sha256 = module$tts_cv_sha256(run_dir, paths)),
          file.path(run_dir, "complete.rds"))
  inference
}

# Args: completed synthetic v2 report directory. Returns NULL once appending
# bytes to its inference CSV causes the report entry point to reject it.
expect_choice_report_inference_hash_error <- function(run_dir) {
  cat("\n", file = file.path(run_dir, "inference.csv"), append = TRUE)
  failure <- tryCatch(plot_context_switch_choice_comparison(run_dir), error = identity)
  stopifnot(inherits(failure, "error"), grepl("changed|hash|digest|integrity", conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Args: runner module and scratch directory. Returns NULL. Captures the caption
# actually sent to the cohort PNG for a two-mouse primary v2 report.
test_context_switch_choice_v2_caption <- function(module, scratch) {
  fixture <- make_context_switch_choice_report_fixture(inference_ready = TRUE)
  run_dir <- write_context_switch_choice_report_fixture(file.path(scratch, "v2 with pairing"), fixture)
  inference <- write_context_switch_choice_v2_report(module, run_dir, "cohort")
  average <- inference[inference$contrast == "average", ]
  persistence <- average[average$outcome == "switch_persistence", ]
  accuracy <- average[average$outcome == "post_first_correct_accuracy", ]
  stopifnot(all(average$n_paired == 2L), is.finite(persistence$p_t_holm),
            accuracy$mean_pp == 25, is.na(accuracy$p_t_holm), accuracy$p_wilcoxon_raw == 0.5)

  metadata <- readRDS(file.path(run_dir, "metadata.rds"))
  expected <- choice_cohort_caption(metadata, inference)
  stopifnot(grepl("paired t", expected, ignore.case = TRUE), grepl("Holm", expected, ignore.case = TRUE),
            grepl("percentage points", expected, fixed = TRUE),
            grepl("2 paired mice|n = 2|n=2", expected, ignore.case = TRUE),
            grepl("previous.side|persistence", expected, ignore.case = TRUE),
            grepl("accuracy|correct choice", expected, ignore.case = TRUE),
            grepl("25\\.00", expected), grepl("unavailable|not estimable", expected, ignore.case = TRUE),
            grepl(format.pval(persistence$p_t_holm, digits = 3), expected, fixed = TRUE))
  legacy <- metadata
  legacy$version <- "context_switch_choice_comparison_v1"
  alternate <- metadata
  alternate$rule_id <- "fitted_modified"
  pilot <- metadata
  pilot$scope$type <- "session"
  stopifnot(!any(grepl("paired t|Holm", c(choice_cohort_caption(legacy, inference),
                                         choice_cohort_caption(alternate, inference),
                                         choice_cohort_caption(pilot, inference)), ignore.case = TRUE)))

  original_layout <- write_choice_layout_png
  on.exit(assign("write_choice_layout_png", original_layout, envir = .GlobalEnv))
  caption_rendered <- NULL
  assign("write_choice_layout_png", function(persistence, retention, accuracy, caption, path) {
    if (basename(path) == "choice_comparison_cohort.png") caption_rendered <<- caption
    original_layout(persistence, retention, accuracy, caption, path)
  }, envir = .GlobalEnv)
  report <- plot_context_switch_choice_comparison(run_dir)
  stopifnot(file.exists(file.path(report, "choice_comparison_cohort.png")), identical(caption_rendered, expected))
  expect_choice_report_inference_hash_error(run_dir)
  invisible(NULL)
}

# Verify cohort plot values, ribbon support, probability anchor and retention layout.
# Args: run_dir/report_dir paths and fixture list. Returns invisible TRUE.
check_context_switch_choice_cohort_plot <- function(run_dir, report_dir, fixture) {
  png_path <- file.path(run_dir, "figures", "choice_comparison_cohort.png")
  source_path <- file.path(report_dir, "choice_comparison_cohort_source.csv")
  stopifnot(file.exists(png_path), file.exists(source_path))
  plot_data <- utils::read.csv(source_path, check.names = FALSE, stringsAsFactors = FALSE)
  required <- c("panel", "label", "outcome", "measure", "position", "mean", "sd", "n_mice",
                "mice", "blocks", "starting_blocks", "remaining_blocks", "lower", "upper")
  stopifnot(all(required %in% names(plot_data)),
    all(c("persistence", "retention", "accuracy") %in% plot_data$panel),
    all(plot_data$position[plot_data$panel == "persistence"] %in% 1:4),
    all(plot_data$position[plot_data$panel == "retention"] %in% 1:4),
    all(plot_data$position[plot_data$panel == "accuracy"] %in% 0:4))
  anchor <- plot_data[plot_data$panel == "accuracy" & plot_data$position == 0L, ]
  stopifnot(nrow(anchor) == 2L, all(anchor$mean == 1), all(anchor$n_mice == 2L))
  met_four <- plot_data[plot_data$panel == "persistence" & plot_data$outcome == "switch_persistence" &
    plot_data$label == "criterion-met" & plot_data$measure == "choice_probability" & plot_data$position == 4L, ]
  unmet_four <- plot_data[plot_data$panel == "persistence" & plot_data$outcome == "switch_persistence" &
    plot_data$label == "criterion-unmet" & plot_data$measure == "choice_probability" & plot_data$position == 4L, ]
  stopifnot(nrow(met_four) == 1L, met_four$mean == .50, met_four$n_mice == 1L, met_four$mice == "mouse_A",
    nrow(unmet_four) == 1L, unmet_four$mean == .10, unmet_four$n_mice == 1L, unmet_four$mice == "mouse_A",
    is.na(unmet_four$lower), is.na(unmet_four$upper))
  accuracy_four <- plot_data[plot_data$panel == "accuracy" & plot_data$position == 4L, ]
  stopifnot(nrow(accuracy_four) == 2L, all(is.na(accuracy_four$mean)), all(accuracy_four$n_mice == 0L))
  retained_four <- plot_data[plot_data$panel == "retention" & plot_data$label == "criterion-unmet" &
    plot_data$measure == "retention" & plot_data$position == 4L, ]
  stopifnot(nrow(retained_four) == 1L, retained_four$mean == .05, retained_four$n_mice == 2L,
    retained_four$starting_blocks == 30L, retained_four$remaining_blocks == 2L)
  for (row in seq_len(nrow(fixture$cohort_estimates))) {
    expected <- fixture$cohort_estimates[row, ]
    observed <- plot_data[plot_data$label == expected$label & plot_data$outcome == expected$outcome &
      plot_data$position == expected$position & plot_data$measure == expected$measure, ]
    stopifnot(nrow(observed) == 1L,
      if (is.finite(expected$mean)) isTRUE(all.equal(observed$mean, expected$mean)) else is.na(observed$mean))
  }
  supported <- plot_data$n_mice >= 2L & is.finite(plot_data$mean)
  stopifnot(all(is.finite(plot_data$lower[supported])), all(is.finite(plot_data$upper[supported])),
    all(is.na(plot_data$lower[!supported])), all(is.na(plot_data$upper[!supported])))

  ci_figure <- file.path(report_dir, "choice_comparison_cohort_ci.png")
  ci_source <- file.path(report_dir, "choice_comparison_cohort_ci_source.csv")
  stopifnot(file.exists(ci_figure), file.exists(ci_source), tools::md5sum(ci_figure)[[1L]] != tools::md5sum(png_path)[[1L]])
  ci <- utils::read.csv(ci_source, check.names = FALSE, stringsAsFactors = FALSE)
  same <- setdiff(names(plot_data), c("lower", "upper"))
  stopifnot(identical(ci[same], plot_data[same]),
            all(is.na(ci$lower[!supported])), all(is.na(ci$upper[!supported])))
  first <- ci[ci$panel == "persistence" & ci$position == 1L & ci$label == "criterion-met", ]
  margin <- stats::qt(.975, 1L) * .05
  stopifnot(isTRUE(all.equal(c(first$lower, first$upper), .75 + c(-margin, margin))),
            all(ci$lower[ci$panel == "accuracy" & ci$position == 0L] == 1),
            all(ci$upper[ci$panel == "accuracy" & ci$position == 0L] == 1))

  persistence <- ci[ci$panel == "persistence", ]
  persistence$label <- factor(persistence$label, levels = c("criterion-met", "criterion-unmet"))
  panel <- choice_probability_panel(persistence, "Persistence", "Choice", c(1, 4), 1:4, interval = "ci")
  errorbar <- vapply(panel$layers, function(layer) inherits(layer$geom, "GeomErrorbar"), logical(1))
  ribbon <- vapply(panel$layers, function(layer) inherits(layer$geom, "GeomRibbon"), logical(1))
  stopifnot(sum(errorbar) == 1L, !any(ribbon))
  bars <- ggplot2::ggplot_build(panel)$data[[which(errorbar)]]
  stopifnot(nrow(bars) == 6L, all(is.finite(bars$ymin)), all(is.finite(bars$ymax)),
            isTRUE(all.equal(sort(bars$ymax), sort(stats::na.omit(persistence$upper)), check.attributes = FALSE)))
  invisible(TRUE)
}

# Exercise cohort and per-mouse plots plus paired differences from saved inputs.
# Input: none. Returns invisible TRUE; any failed acceptance check stops Rscript.
test_context_switch_choice_saved_report <- function() {
  root <- get_context_switch_choice_report_root()
  plot_script <- file.path(root, "plot_context_switch_choice_comparison.R")
  stopifnot(file.exists(plot_script))
  source(plot_script, local = .GlobalEnv)
  module <- new.env(parent = globalenv())
  source(file.path(root, "run_context_switch_choice_comparison.R"), local = module)
  scratch_root <- file.path(dirname(dirname(root)), "data", "context_switch_choice_report_test")
  dir.create(scratch_root, recursive = TRUE, showWarnings = FALSE)
  scratch <- tempfile("fixture_", tmpdir = scratch_root)
  dir.create(scratch)
  on.exit(unlink(scratch, recursive = TRUE, force = TRUE), add = TRUE)
  fixture <- make_context_switch_choice_report_fixture()
  run_dir <- write_context_switch_choice_report_fixture(scratch, fixture)
  source_names <- c("mouse_estimates.rds", "cohort_estimates.csv", "paired_mouse_estimates.csv",
                    "metadata.rds", "complete.rds")
  before <- tools::md5sum(file.path(run_dir, source_names))
  report_dir <- plot_context_switch_choice_comparison(run_dir)
  stopifnot(is.character(report_dir), length(report_dir) == 1L, dir.exists(report_dir),
    identical(report_dir, normalizePath(report_dir, mustWork = TRUE)))
  check_context_switch_choice_cohort_plot(run_dir, report_dir, fixture)

  expected_mouse_plots <- file.path(run_dir, "figures", paste0("choice_comparison_", c("mouse_A", "mouse_B"), ".png"))
  stopifnot(all(file.exists(expected_mouse_plots)),
    file.exists(file.path(run_dir, "figures", "paired_mouse_differences.png")))
  for (mouse in c("mouse_A", "mouse_B")) {
    mouse_source <- file.path(report_dir, paste0("choice_comparison_", mouse, "_source.csv"))
    stopifnot(file.exists(mouse_source))
    data <- utils::read.csv(mouse_source, check.names = FALSE, stringsAsFactors = FALSE)
    stopifnot(all(c("panel", "label", "outcome", "measure", "position", "mean", "session_sd",
                    "n_sessions", "blocks", "starting_blocks", "remaining_blocks") %in% names(data)))
    met_four <- data[data$panel == "persistence" & data$label == "criterion-met" &
      data$measure == "choice_probability" & data$position == 4L, ]
    stopifnot(nrow(met_four) == 1L, is.finite(met_four$mean))
  }
  mouse_b <- utils::read.csv(file.path(report_dir, "choice_comparison_mouse_B_source.csv"),
    check.names = FALSE, stringsAsFactors = FALSE)
  unmet_choice_four <- mouse_b[mouse_b$panel == "persistence" & mouse_b$label == "criterion-unmet" &
    mouse_b$measure == "choice_probability" & mouse_b$position == 4L, ]
  unmet_retention_four <- mouse_b[mouse_b$panel == "retention" & mouse_b$label == "criterion-unmet" &
    mouse_b$measure == "retention" & mouse_b$position == 4L, ]
  stopifnot(nrow(unmet_choice_four) == 1L, is.na(unmet_choice_four$mean),
    nrow(unmet_retention_four) == 1L, unmet_retention_four$mean == 0)

  paired_source <- file.path(report_dir, "paired_mouse_differences_source.csv")
  stopifnot(file.exists(paired_source))
  paired <- utils::read.csv(paired_source, check.names = FALSE, stringsAsFactors = FALSE)
  stopifnot(all(c("mouse", "outcome", "measure", "position", "difference_pp") %in% names(paired)),
    !any(paired$outcome == "switch_persistence" & paired$measure == "choice_probability" & paired$position == 4L & paired$mouse == "mouse_B"),
    any(paired$outcome == "switch_persistence" & paired$measure == "retention" & paired$position == 4L & paired$mouse == "mouse_B"))
  stopifnot(identical(before, tools::md5sum(file.path(run_dir, source_names))))
  cli <- system2(file.path(R.home("bin"), "Rscript"), c(shQuote(plot_script), "--run-dir", shQuote(run_dir)),
    stdout = TRUE, stderr = TRUE)
  cli_status <- attr(cli, "status")
  if (is.null(cli_status)) cli_status <- 0L
  stopifnot(cli_status == 0L)

  # Model the single-session pilot where only one group is present.
  pilot_root <- file.path(scratch, "pilot")
  pilot <- fixture
  pilot$mouse_estimates <- subset(fixture$mouse_estimates, mouse == "mouse_A")
  pilot$mouse_estimates$n_sessions <- as.integer(pilot$mouse_estimates$label == "criterion-met")
  pilot$mouse_estimates$mean[pilot$mouse_estimates$n_sessions == 0L] <- NA_real_
  pilot$mouse_estimates$sd <- NA_real_
  pilot$cohort_estimates$mean <- pilot$cohort_estimates$sd <- NA_real_
  pilot$cohort_estimates$n_mice <- 0L
  pilot$cohort_estimates$mice <- ""
  pilot$paired_mouse_estimates <- pilot$paired_mouse_estimates[FALSE, ]
  pilot_dir <- write_context_switch_choice_report_fixture(pilot_root, pilot)
  pilot_inference <- write_context_switch_choice_v2_report(module, pilot_dir, "session")
  stopifnot(all(pilot_inference$n_paired == 0L), all(is.na(pilot_inference$p_t_holm)),
            !grepl("paired t|Holm", choice_cohort_caption(readRDS(file.path(pilot_dir, "metadata.rds")), pilot_inference),
                   ignore.case = TRUE))
  pilot_report <- plot_context_switch_choice_comparison(pilot_dir)
  stopifnot(all(file.exists(file.path(pilot_report, c("choice_comparison_cohort.png",
    "choice_comparison_mouse_A.png", "paired_mouse_differences.png")))))
  expect_choice_report_inference_hash_error(pilot_dir)
  test_context_switch_choice_v2_caption(module, scratch)
  invisible(TRUE)
}

test_context_switch_choice_saved_report()
