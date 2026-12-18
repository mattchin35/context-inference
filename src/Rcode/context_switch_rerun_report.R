# Render scoped reports from their exact completed numerical runs.

for (.rerun_plotter in c("plot_tts_cv.R", "plot_context_switch_choice_comparison.R", "plot_context_switch_engagement.R",
                        "plot_context_switch_heldout.R", "run_context_switch_choice_comparison.R",
                        "context_switch_rule_comparison.R")) {
  source(file.path(report_renderer_dir, .rerun_plotter), local = TRUE)
}
rm(.rerun_plotter)

# Inputs: completed directory, relative filenames and optional expected
# completion-marker digest. Returns the verified marker or stops with paths.
rerun_verify_stage <- function(directory, files, digest = NULL) {
  if (is.null(directory) || !length(directory)) stop("A required completed stage is missing.", call. = FALSE)
  marker <- read_choice_completion(directory, files)
  if (is.null(marker) && file.exists(file.path(directory, "complete.rds"))) {
    # The CV runner predates the outcome stages and uses files_sha256.
    cv_marker <- readRDS(file.path(directory, "complete.rds"))
    hashes <- cv_marker$files_sha256
    if (is.character(hashes) && all(files %in% names(hashes)) &&
        identical(hashes[files], tts_cv_sha256(directory, files))) marker <- cv_marker
  }
  if (is.null(marker) || (!is.null(digest) && !identical(unname(tts_cv_sha256(directory, "complete.rds")), digest))) {
    stop("Completed stage SHA-256 verification failed for ", paste(file.path(directory, files), collapse = ", "), call. = FALSE)
  }
  marker
}

# Inputs: completed directory, relative filename and optional marker digest.
# Returns a verified R object, with original keys and numerical units intact.
rerun_stage_rds <- function(directory, file, digest = NULL) {
  rerun_verify_stage(directory, file, digest)
  readRDS(file.path(directory, file))
}

# Inputs and verification as above for a CSV. Returns a data frame with rule
# versions read as identifiers when present, preserving numerical columns.
rerun_stage_csv <- function(directory, file, digest = NULL) {
  rerun_verify_stage(directory, file, digest)
  path <- file.path(directory, file)
  columns <- names(utils::read.csv(path, nrows = 0L, check.names = FALSE))
  classes <- if ("rule_version" %in% columns) c(rule_version = "character") else NA
  utils::read.csv(path, colClasses = classes, check.names = FALSE, stringsAsFactors = FALSE)
}

# Inputs: saved rerun configuration and exact rule. Returns verified numerical
# tables for comparison and rendering; the full classifier is read once.
read_rerun_rule_tables <- function(saved, key, labels, include_robustness = TRUE) {
  stages <- saved$stages$rules[[key]]
  rule <- saved$rules[[key]]
  read <- function(directory, file) rerun_stage_rds(directory, file, saved$stage_marker_sha256[[directory]])
  list(rule = rule, labels = labels[labels$rule_id == rule$rule_id & labels$rule_version == rule$rule_version, ],
    choice = read(stages$choice, "inference_tables.rds"), order = read(stages$order, "session_order_summary.rds"),
    engagement = read(stages$engagement, "tables.rds"), heldout = read(stages$heldout, "tables.rds"),
    robustness = if (include_robustness && !is.null(stages$robustness)) read(stages$robustness, "tables.rds"))
}

# Inputs: saved rerun and destination root. Reads only completed numerical
# results and saved example evidence. Returns the absolute new report path.
render_saved_context_switch_report <- function(saved, output_root) {
  clock_start <- proc.time()[["elapsed"]]
  if (!identical(saved$version, "context_switch_rerun_v1")) stop("Unknown saved context-switch rerun version.")
  paths <- names(saved$stage_marker_sha256)
  markers <- file.path(paths, "complete.rds")
  if (!identical(unname(heldout_path_hashes(markers)), unname(saved$stage_marker_sha256))) {
    stop("A saved numerical stage completion marker changed (SHA-256).", call. = FALSE)
  }
  stages <- saved$stages
  digests <- saved$stage_marker_sha256
  labels <- rerun_stage_rds(stages$classification, "labels.rds", digests[[stages$classification]])
  features <- rerun_stage_csv(stages$criterion, "features.csv", digests[[stages$criterion]])
  full <- c(saved$request$reference, saved$request$full)
  rule_tables <- stats::setNames(lapply(full, function(key) read_rerun_rule_tables(saved, key, labels)), full)
  comparison <- if (length(saved$request$compare)) {
    rerun_stage_rds(stages$comparison, "comparison.rds", digests[[stages$comparison]])
  }
  if (!is.null(stages$cv)) {
    cv_inputs <- paste0(c("fold_manifest", "predictions", "model_scores", "session_scores", "contrasts", "diagnostics"), ".csv")
    rerun_verify_stage(stages$cv, cv_inputs, digests[[stages$cv]])
  }
  dir.create(output_root, recursive = TRUE, showWarnings = FALSE)
  output_root <- normalizePath(output_root, mustWork = TRUE)
  final <- file.path(output_root, report_new_directory_name(output_root))
  pending <- tempfile(".context_switch_report_stage_", tmpdir = output_root)
  if (!dir.create(pending)) stop("Could not create a report directory.", call. = FALSE)
  on.exit(unlink(pending, recursive = TRUE), add = TRUE)
  warnings <- character()
  withCallingHandlers({
    cv <- if (!is.null(stages$cv)) plot_tts_cv(stages$cv, figure_dir = file.path(pending, "cv"))
    if (!is.null(cv)) {
      published_cv <- cv
      for (name in c("path", "source_path", "caption_path")) published_cv[[name]] <- basename(cv[[name]])
      utils::write.csv(published_cv, file.path(pending, "cv", "figure_manifest.csv"), row.names = FALSE, na = "")
    }
    write_rerun_provenance(saved, pending)
    reference <- saved$request$reference
    render_saved_rule_report(saved, reference, rule_tables[[reference]], features, pending, cv)
    for (key in saved$request$full) {
      directory <- file.path(pending, "alternatives", key)
      dir.create(directory, recursive = TRUE)
      render_saved_rule_report(saved, key, rule_tables[[key]], features, directory, cv)
    }
    if (!is.null(comparison)) write_rerun_comparison(saved, comparison, pending)
    }, warning = function(warning) {
      warnings <<- c(warnings, conditionMessage(warning))
      invokeRestart("muffleWarning")
    })
  saved$render_version <- "context_switch_rerun_report_v4"
  saveRDS(saved, file.path(pending, "run.rds"))
  writeLines(c(paste("Rendered", format(Sys.time(), usetz = TRUE)),
    sprintf("Analysis stage duration %.2f seconds.", saved$elapsed_seconds),
    sprintf("Render duration %.2f seconds.", proc.time()[["elapsed"]] - clock_start),
    if (length(c(saved$warnings, warnings))) paste("Warning:", unique(c(saved$warnings, warnings)))),
    file.path(pending, "run.log"))
  reports <- list.files(pending, pattern = "^REPORT[.]md$", full.names = TRUE, recursive = TRUE)
  for (report in reports) verify_rerun_report_links(report)
  outputs <- list.files(pending, recursive = TRUE)
  saveRDS(list(version = saved$render_version, output_sha256 = tts_cv_sha256(pending, outputs)),
    file.path(pending, "complete.rds"))
  if (!file.rename(pending, final)) stop("Could not publish completed report directory: ", final, call. = FALSE)
  normalizePath(final, mustWork = TRUE)
}

# Input: saved rerun configuration and writable report directory. Archives
# the exact file digests, selected owners/ranks/seeds and executing scripts.
write_rerun_provenance <- function(saved, directory) {
  tables <- list(recorded_history = saved$history, selected_roster = saved$roster, input_manifest = saved$source_manifest,
    source_status = saved$snapshot$status, prediction_support = saved$snapshot$cv_support)
  for (name in names(tables)) utils::write.csv(tables[[name]], file.path(directory, paste0(name, ".csv")), row.names = FALSE, na = "")
  changes <- saved$snapshot$changes
  if (is.data.frame(changes) && nrow(changes)) utils::write.csv(changes, file.path(directory, "snapshot_changes.csv"), row.names = FALSE)
  scripts <- c("run_context_switch_rerun.R", "context_switch_rerun_report.R", "render_context_switch_report.R",
    "context_switch_cohort.R", "plot_context_switch_report_main.R", "plot_context_switch_report_support.R",
    "plot_context_switch_choice_comparison.R", "plot_context_switch_engagement.R", "plot_context_switch_engagement_overview.R",
    "plot_context_switch_heldout.R", "plot_tts_cv.R", "plot_tts_session_order.R")
  parent <- file.path(directory, "scripts")
  dir.create(parent)
  if (!all(file.copy(file.path(report_renderer_dir, scripts), parent))) stop("Could not archive the report scripts.")
  invisible(NULL)
}

# Input: one report Markdown path. Requires every emitted local link to resolve
# and every PNG to have a valid signature. Returns invisible NULL.
verify_rerun_report_links <- function(path) {
  lines <- readLines(path, warn = FALSE)
  matches <- regmatches(lines, gregexpr("\\[[^]]*\\]\\([^)]+\\)", lines))
  targets <- sub("^.*\\(([^)]+)\\)$", "\\1", unlist(matches, use.names = FALSE))
  files <- file.path(dirname(path), utils::URLdecode(targets))
  if (any(!file.exists(files))) stop("Report link could not be verified: ", paste(targets[!file.exists(files)], collapse = ", "))
  png <- files[grepl("[.]png$", files)]
  signature <- as.raw(c(137, 80, 78, 71, 13, 10, 26, 10))
  for (asset in png) if (!identical(readBin(asset, "raw", 8L), signature)) stop("Invalid report PNG: ", asset)
  invisible(NULL)
}

# Args: panel ID, absolute numerical input paths and producer name, with
# optional figure basename. Returns manifest rows with input digests.
rerun_panel_sources <- function(panel, paths, producer, asset = "") {
  data.frame(panel_id = panel, input_path = paths, producer = producer, asset = asset,
    input_sha256 = heldout_path_hashes(paths), row.names = NULL)
}

# Args: saved rerun and already checked tables for one exact rule, criterion
# feature data, output directory and optional generated CV figure manifest.
# Writes the six main and two supporting report sections and provenance.
render_saved_rule_report <- function(saved, key, tables, features, directory, cv) {
  stages <- saved$stages$rules[[key]]
  example <- saved$example
  rule <- tables$rule
  pilot <- saved$scope$type == "session"
  labels <- tables$labels
  out <- function(name) file.path(directory, name)
  input <- function(stage, name) {
    path <- stages[[stage]]
    rerun_verify_stage(path, name, saved$stage_marker_sha256[[path]])
    file.path(path, name)
  }
  plot <- function(object, name, width = 9, height = 5) report_save_plot(object, out(name), width, height)
  link <- function(name, label, embedded = TRUE) {
    if (!file.exists(out(name))) return(character())
    sprintf("%s[%s](%s)", if (embedded) "!" else "", label, name)
  }
  inventory <- rbind(
    rerun_panel_sources("2B", file.path(saved$stages$criterion, "features.csv"), "plot_report_penalty_slopes", "2B.png"),
    rerun_panel_sources("3A", file.path(saved$stages$classification, "labels.rds"), "plot_report_rule_features", "3A.png"),
    rerun_panel_sources("4A", input("order", "session_order_summary.rds"), "plot_report_timeline", "4A.png"),
    rerun_panel_sources("4B", input("order", "session_order_summary.rds"), "session_order_difference_plot", "4B.png"),
    rerun_panel_sources("5A-D", input("choice", c("metadata.rds", "cohort_estimates.csv", "mouse_estimates.rds",
      "paired_mouse_estimates.csv", "inference_tables.rds", "inference.csv")), "plot_context_switch_choice_comparison"),
    rerun_panel_sources("6A-C", input("engagement", c("tables.rds", "session_selections.csv", "session_counts.csv",
      "mouse_differences.csv", "inference.csv", "support.csv")), "plot_engagement_overview"),
    rerun_panel_sources("S1A-B", input("heldout", "tables.rds"), "plot_context_switch_heldout"),
    rerun_panel_sources("S2A-B", input("robustness", "tables.rds"), "plot_report_omissions"))
  if (!is.null(example$met_session)) {
    plot(plot_report_trial_strip(example$trials, example$block_ix, example$anchor_trial, example$next_choice_trial), "1A.png", 10, 3.8)
    plot(plot_report_example_fit(example$plot_rows, example$block_ix, by_side = FALSE), "2A_combined.png")
    plot(plot_report_example_fit(example$plot_rows, example$block_ix), "2A.png")
    worked <- labels[match(c(example$met_session, example$unmet_session), labels$session), ]
    example_text <- sprintf("%s, original block %d, illustrates the first correct trial %d and next valid choice %d. Its partner is %s.",
      example$met_session, example$block_ix, example$anchor_trial, example$next_choice_trial, example$unmet_session)
    if (isTRUE(example$post_omission_latency)) example_text <- paste(example_text,
      "Both consecutive attempts qualify, so the next choice also illustrates post-omission latency.")
    worked_text <- paste(sprintf("%s is **%s** under `%s`.", worked$session, worked$label, key), collapse = " ")
    inventory <- rbind(inventory, data.frame(panel_id = c("1A", "1A", "1A", "2A"), input_path =
      c(example$accuracy_path, example$persistence_path, example$trial_path, example$fit_path),
      producer = c(rep("select_report_example", 3L), "criterion_session_plot_data"),
      asset = c(rep("1A.png", 3L), "2A.png"), input_sha256 =
      c(example$accuracy_sha256, example$persistence_sha256, example$trial_sha256, example$fit_sha256)))
  } else {
    example_text <- paste("Worked example unavailable.", example$reason)
    worked_text <- character()
  }
  cv_text <- rerun_cv_text(saved, cv)
  if (!is.null(cv)) {
    selected <- cv[match(c("rmse_weightings", "session_rmse_by_model"), cv$figure_id), ]
    if (!all(selected$status %in% "written")) stop("Could not render both required CV figures.", call. = FALSE)
    for (i in seq_len(nrow(selected))) {
      from <- selected$path[i]
      target <- out(basename(from))
      if (!file.copy(from, target) || !identical(unname(heldout_path_hashes(from)), unname(heldout_path_hashes(target)))) {
        stop("Could not verify the generated CV figure ", from, ".", call. = FALSE)
      }
    }
    diagnostics_path <- file.path(saved$stages$cv, "diagnostics.csv")
    diagnostics_copy <- out("cv_diagnostics.csv")
    if (!file.copy(diagnostics_path, diagnostics_copy) ||
        !identical(unname(heldout_path_hashes(diagnostics_path)), unname(heldout_path_hashes(diagnostics_copy)))) {
      stop("Could not verify the copied CV diagnostics ", diagnostics_path, ".", call. = FALSE)
    }
    inventory <- rbind(inventory, rerun_panel_sources("1B-C", file.path(saved$stages$cv,
      c("model_scores.csv", "session_scores.csv", "fold_manifest.csv")), "plot_tts_cv"),
      rerun_panel_sources("1B-C", diagnostics_path, "run_tts_cv", basename(diagnostics_copy)))
  }
  penalty <- rerun_penalty_text(features, rule)
  if (penalty$paired) plot(plot_report_penalty_slopes(features, rule$abs_slope_limit, rule$slope_inclusive), "2B.png", 7.5, 6.5)
  feature_keys <- c("B", rule$location_field, rule$spread_field)
  feature_values <- do.call(rbind, lapply(feature_keys, function(name) data.frame(labels[c("mouse", "session", "label")],
    feature = name, value = labels[[name]])))
  guides <- data.frame(feature = c("B", feature_keys),
    cutoff = c(-rule$abs_slope_limit, rule$abs_slope_limit, rule$location_limit, rule$spread_limit))
  if (any(is.finite(feature_values$value))) plot(plot_report_rule_features(feature_values, guides,
    c(example$met_session, example$unmet_session)), "3A.png", 9, 5.5)
  utils::write.csv(feature_values, out("rule_features.csv"), row.names = FALSE, na = "")
  utils::write.csv(guides, out("rule_cutoffs.csv"), row.names = FALSE)

  order <- tables$order
  plot(plot_report_timeline(order$session_points), "4A.png", 8, 5)
  if (any(is.finite(order$mouse_differences$difference))) {
    plot(session_order_difference_plot(order$mouse_differences, order$cohort_comparison), "4B.png", 8, 6)
  }
  counts <- tables$heldout$reference$counts
  has_choices <- any(is.finite(counts$blocks) & counts$blocks > 0L & counts$session %in% labels$session[labels$label %in% choice_labels])
  if (has_choices) plot_context_switch_choice_comparison(stages$choice, figure_dir = directory, include_mouse = pilot)
  choice_ci_figure <- "choice_comparison_cohort_ci.png"
  if (file.exists(out(choice_ci_figure))) {
    inventory <- rbind(inventory, rerun_panel_sources("5A", input("choice", "cohort_estimates.csv"),
      "plot_context_switch_choice_comparison", choice_ci_figure))
  }
  averages <- tables$choice$inference$contrast == "average"
  if (any(tables$choice$inference$n_paired[averages] > 0L)) {
    plot(plot_report_choice_averages(tables$choice$mouse_differences), "5C.png", 9, 6)
  }
  latency <- render_rerun_latency(stages$engagement, tables$engagement, directory, pilot)
  heldout <- tables$heldout
  if (nrow(heldout$session_index) && (pilot || any(heldout$split$inference$n_paired > 0L))) {
    plot_context_switch_heldout(stages$heldout, figure_dir = directory, include_mouse = FALSE)
  }
  if (any(is.finite(heldout$split$inference$mean_pp)) || any(is.finite(heldout$reference$inference$mean_pp))) {
    plot(plot_report_split_averages(heldout$reference$inference, heldout$split$inference), "S1B.png", 11, 6)
  }
  robustness <- tables$robustness
  if (any(is.finite(robustness$influence$omissions$omitted_mean))) {
    plot(plot_report_omissions(robustness$influence$omissions, robustness$omissions), "S2A.png", 11, 8)
  }
  utils::write.csv(inventory, out("sources.csv"), row.names = FALSE)
  write_rerun_panel_tables(tables, directory)
  missing <- rerun_unavailable_rows(saved, tables)
  caption <- rerun_rule_caption(rule)
  first <- identical(key, saved$request$reference)
  alternatives <- if (first) c(if (length(saved$request$compare)) "[Compare criterion rules](comparison/REPORT.md)",
    sprintf("[Full report for %s](alternatives/%s/REPORT.md)", saved$request$full, saved$request$full)) else
      "[Reference report](../../REPORT.md)"
  lines <- c("# Context switching across fitted session groups", "", "## Study question and cohort", "",
    sprintf("Cohort **%s**. Rule **%s**. %d selected sessions from %d mice in this report.", saved$request$cohort, key,
      nrow(labels), length(unique(labels$mouse))), if (pilot) "Pilot scope. Paired cohort inference is unavailable for a single session.",
    alternatives, "", "## Figure 1. Trials to switch and model selection", "", "### 1A. Define trials to switch", "",
    link("1A.png", "Worked block trial sequence"), example_text, "", "### 1B-C. Choose the session model", "",
    link("rmse_weightings.png", "Cross-validated RMSE by weighting"), link("session_rmse_by_model.png", "Session RMSE by model"), cv_text,
    if (!is.null(cv)) c("", link("cv_diagnostics.csv", "Fold and full-fit diagnostics", FALSE)),
    "", "## Figure 2. Characterize independent session fits", "", "### 2A. Independent session fit", "",
    link("2A_combined.png", "Worked session, both correct sides"), link("2A.png", "Worked session by correct side"),
    if (is.null(example$met_session)) example_text else "Both views show the additive M3 fit at lambda.min. Point size shows overlapping blocks.",
    "", "### 2B. Choose the penalty", "", link("2B.png", "Paired reward slopes by penalty"), penalty$text,
    "", "## Figure 3. Apply and count the criterion", "", "### 3A. Apply the criterion", "",
    link("3A.png", "Rule features and worked sessions"), caption, worked_text,
    if (pilot) sprintf("%s: %s, %d eligible fitted blocks. %s.", labels$session, labels$label, labels$n_eligible,
      paste(paste(unname(classification_feature_names()[feature_keys]),
        rerun_number(unlist(labels[feature_keys], use.names = FALSE)), sep = " = "), collapse = "; ")),
    if (!any(is.finite(feature_values$value))) "Criterion features are unavailable because no eligible fit produced estimates.",
    "", "### 3B. Count the sessions", "", rerun_counts_table(order$mouse_groups),
    "", "## Figure 4A-B. Recorded task exposure", "", "### 4A. Session positions", "",
    link("4A.png", "Recorded session order by mouse"), "Exposure is the chronological position among this mouse's recorded task sessions, before selection.",
    "", "### 4B. Paired within-mouse shifts", "", link("4B.png", "Met-minus-unmet shifts in session order"),
    "The primary paired t-test evaluates the mean within-mouse shift.",
    describe_session_order_inference(order$cohort_comparison)[-1L],
    "", "## Figure 5. Choice behavior at the two anchors", "", "### 5A-B. Cohort curves and paired mice", "",
    link("choice_comparison_cohort.png", "Choice outcomes by criterion group"),
    link(choice_ci_figure, "Figure 5A with pointwise 95% confidence intervals", FALSE),
    link("paired_mouse_differences.png", "Paired mice by choice position"),
    if (pilot) link(paste0("choice_comparison_", labels$mouse, ".png"), "Observed choice proportions for the pilot session"),
    "[Whole-session choice counts](whole_session_choice_counts.csv) give successes and contributing blocks by selection and choice.",
    "Persistence starts on block entry and retention shows the proportion of blocks still contributing. Accuracy position 0 is the first correct choice.",
    "", "### 5C. Four-choice average differences by mouse", "", link("5C.png", "Mouse differences in four-choice averages"),
    if (!any(tables$choice$inference$n_paired > 0L)) "Choice differences are unavailable because no mouse contributed both labels at a planned contrast.",
    "", "### 5D. Paired inference", "", rerun_choice_inference(tables$choice$inference),
    "", "## Figure 6A-C. Choice latency", "", "### 6A. Choice latency by criterion group", "",
    link("engagement_cohort_overview.png", "Paired latency and inference by group"), link("engagement_pilot_sessions.png", "Pilot session latency"),
    latency, "", "### 6B-C. Mouse differences and session medians", "",
    link("engagement_mouse_differences.png", "Mouse latency differences"),
    link("engagement_session_latency_cloud.png", "Session latency medians"),
    link("engagement_session_latency_cloud_after_omission.png", "Post-omission session medians", FALSE),
    link("engagement_session_latency_cloud_after_reward.png", "Post-reward session medians", FALSE),
    "", "## Supporting Figure S1. Shared and held-out blocks", "", "### S1A. Whole-session and five-fold effects", "",
    link("effect_estimates.png", "Choice effects by position"), link("pilot_split_counts.png", "Held-out block eligibility and counts"),
    rerun_heldout_text(heldout), "", "### S1B. Split estimates", "", link("S1B.png", "Whole-session and split averages"),
    link("behavioral_curves.png", "Behavioral curves by split", FALSE),
    "", "## Supporting Figure S2. Robustness checks", "", "### S2A. Omission checks", "",
    link("S2A.png", "Mouse and applicable session omission estimates"),
    if (!file.exists(out("S2A.png"))) "Leave-one-mouse-out estimates are unavailable with the observed paired support.",
    "", "### S2B. Choice-4 support", "", rerun_choice4_markdown(robustness$support),
    if (length(missing)) c("", "## Coverage and unavailable inputs", "", missing), "", "## Sources", "",
    "[Panel source manifest](sources.csv) lists the exact numerical inputs and their SHA-256 digests.",
    "[Rule features](rule_features.csv) and [active cutoffs](rule_cutoffs.csv)",
    "[Choice inference](choice_inference.csv), [latency inference](latency_inference.csv) and [held-out inference](split_inference.csv)",
    "[Recorded exposure points](session_points.csv), [timed session selections](session_selections.csv) and [choice-4 support](choice4_support.csv)",
    if (!is.null(cv)) sprintf("[Cross-validation figure manifest](%scv/figure_manifest.csv)", if (first) "" else "../../"),
    if (first) c("[Recorded task history](recorded_history.csv), [selected roster and seeds](selected_roster.csv), [inputs and hashes](input_manifest.csv)",
      "[Source availability](source_status.csv), [prediction support](prediction_support.csv) and [run log](run.log)",
      link("snapshot_changes.csv", "Snapshot refresh changes", FALSE)))
  writeLines(lines, out("REPORT.md"))
  invisible(NULL)
}

# Inputs: saved rerun and applicable CV figure manifest. Returns the observed
# M3 prediction results, weighting definitions and coverage by model, or
# the limiting owners. The saved RMSE values are in choices.
rerun_cv_text <- function(saved, figures) {
  if (is.null(figures)) {
    if (saved$scope$type == "session") return("Cohort prediction is unavailable for a single-session pilot.")
    support <- saved$snapshot$cv_support
    limiting <- support[support$limiting, ]
    return(paste("Cross-validated prediction is unavailable. Sessions with fewer than two eligible folds:",
      paste(limiting$session, collapse = ", ")))
  }
  directory <- saved$stages$cv
  digest <- saved$stage_marker_sha256[[directory]]
  scores <- rerun_stage_csv(directory, "model_scores.csv", digest)
  diagnostics <- rerun_stage_csv(directory, "diagnostics.csv", digest)
  notes <- tts_cv_fold_notes(diagnostics, scores)
  score <- scores[scores$model_id == "M3", ]
  if (is.finite(score$rmse_equal_session)) {
    outcome <- sprintf("Observed M3 RMSE in choices was %.3f (equal session), %.3f (pooled blocks), and %.3f (equal mouse).",
      score$rmse_equal_session, score$rmse_pooled_blocks, score$rmse_equal_mouse)
  } else {
    outcome <- sprintf("M3 RMSE is unavailable because it scored %d of %d held-out blocks.", score$n_scored, score$n_expected)
  }
  rmse <- ifelse(is.finite(scores$rmse_equal_session), sprintf("%.3f", scores$rmse_equal_session), "Unavailable")
  coverage <- sprintf("%d / %d", scores$n_scored, scores$n_expected)
  headings <- c("Model", "Equal-session RMSE (choices)", "Held-out blocks scored")
  cells <- cbind(scores$model_id, rmse, coverage)
  common_count <- tts_cv_common_block_count(scores)
  if (!is.na(common_count)) {
    common <- scores$rmse_common_equal_session
    headings <- c(headings, "Common-block RMSE (choices)")
    cells <- cbind(cells, ifelse(is.finite(common), sprintf("%.3f", common), "Unavailable"))
  }
  if (any(nzchar(notes))) {
    headings <- c(headings, "Fold diagnostics")
    cells <- cbind(cells, notes)
  }
  c("M3 uses a common previous-reward slope across correct sides. RMSE is measured in choices.",
    "Equal session weights each session MSE equally. Pooled blocks weights each held-out block equally. Equal mouse first averages session MSE within mouse and then weights mice equally.",
    outcome,
    if (!is.na(common_count)) sprintf("The common-block RMSE column weights sessions equally on the same %d of %d held-out blocks across candidates with scores.",
      common_count, scores$n_expected[1L]),
    "", report_markdown_table(headings, cells))
}

# Inputs: one registry row and no data. Returns fields and limits with units
# and the rule's actual slope comparator for the report.
rerun_rule_caption <- function(rule) {
  names <- classification_feature_names()
  sprintf("The active rule requires |B| %s %g choices per previous reward, %s <= %g, and %s <= %g.",
    if (rule$slope_inclusive) "<=" else "<", rule$abs_slope_limit,
    names[[rule$location_field]], rule$location_limit, names[[rule$spread_field]], rule$spread_limit)
}

# Inputs: criterion feature rows and one active rule. Returns the paired
# penalty support and observed slope pass counts using that rule's comparator.
rerun_penalty_text <- function(features, rule) {
  additive <- features[features$model_formula == "rewards_plus_side" & features$status == "ok", ]
  columns <- c("mouse", "session", "average_reward_slope")
  first <- additive[additive$lambda_choice == "lambda.min", columns]
  second <- additive[additive$lambda_choice == "lambda.1se", columns]
  pairs <- merge(first, second, by = c("mouse", "session"))
  if (!nrow(pairs)) return(list(paired = FALSE, text = "Penalty comparison unavailable because no session has both additive fits."))
  comparator <- if (rule$slope_inclusive) `<=` else `<`
  minimum <- comparator(abs(pairs$average_reward_slope.x), rule$abs_slope_limit)
  one_se <- comparator(abs(pairs$average_reward_slope.y), rule$abs_slope_limit)
  list(paired = TRUE, text = sprintf(paste("Among %d sessions with both additive fits, %d met the slope condition at lambda.min and %d",
    "at lambda.1se. %d moved inside the %s cutoff and %d moved outside. The analysis uses lambda.min."),
    nrow(pairs), sum(minimum), sum(one_se), sum(!minimum & one_se), if (rule$slope_inclusive) "inclusive" else "strict",
    sum(minimum & !one_se)))
}

# Input: recorded-order mouse/group counts. Returns a Markdown table showing
# exact met, unmet and unavailable counts for every roster mouse and total.
rerun_counts_table <- function(groups) {
  mice <- sort(unique(groups$mouse))
  counts <- vapply(c("criterion-met", "criterion-unmet", "unavailable"), function(label) {
    rows <- groups[groups$label == label, ]
    rows$n_sessions[match(mice, rows$mouse)]
  }, integer(length(mice)))
  counts <- matrix(counts, nrow = length(mice), ncol = 3L)
  report_markdown_table(c("Mouse", "Criterion met", "Criterion unmet", "Unavailable"),
    rbind(cbind(mice, counts), c("Total", colSums(counts))))
}

# Input: ten saved whole-session choice inference rows (percentage points).
# Returns a Markdown table with exact support and the two Holm families.
rerun_choice_inference <- function(rows) {
  order <- match(rows$outcome, names(report_support_outcomes))
  contrast <- match(rows$contrast, c(paste0("choice_", 1:4), "average"))
  rows <- rows[order(order, contrast), ]
  labels <- c(paste("Choice", 1:4), "Average, choices 1-4")
  c("Separate five-test Holm families apply to persistence and accuracy. The paired t-test is primary and the signed-rank test is secondary.", "",
    report_markdown_table(c("Outcome", "Contrast", "Paired mice", "Mean (pp)", "Pointwise 95% CI (pp)", "Paired d_z", "p_t_holm", "p_wilcoxon_holm"),
      cbind(unname(report_support_outcomes[rows$outcome]), labels[match(rows$contrast, c(paste0("choice_", 1:4), "average"))],
        rows$n_paired, rerun_number(rows$mean_pp), rerun_interval(rows$ci_lower_pp, rows$ci_upper_pp),
        rerun_number(rows$d_z), rerun_p(rows$p_t_holm), rerun_p(rows$p_wilcoxon_holm))))
}

# Args: numeric vector in the units shown by its table header. Formats finite
# estimates and leaves unmeasured results explicitly unavailable.
rerun_number <- function(values) ifelse(is.finite(values), sprintf("%.2f", values), "unavailable")

# Args: paired numeric lower/upper bounds in a shared unit. Formats intervals.
rerun_interval <- function(lower, upper) {
  ifelse(is.finite(lower) & is.finite(upper), sprintf("[%.2f, %.2f]", lower, upper), "unavailable")
}

# Args: numeric p-values, possibly unavailable. Returns formatted text.
rerun_p <- function(values) ifelse(is.finite(values), format.pval(values, digits = 3L), "unavailable")

# Inputs: completed latency stage, its saved tables, destination and pilot
# flag. Produces figures from seconds and a report table displaying milliseconds.
render_rerun_latency <- function(stage, tables, directory, pilot) {
  inference <- tables$inference
  timed <- tables$session_selections
  reason <- inference$unavailable_reason
  if (is.null(reason)) reason <- rep("", nrow(inference))
  absent <- !is.finite(inference$mean_difference_s) & !nzchar(reason)
  reason[absent] <- if (pilot) "A single session cannot form paired groups." else
    "No mouse contributed timed values in both criterion groups for this endpoint."
  reason <- gsub("_", " ", reason, fixed = TRUE)
  if ((pilot && nrow(timed)) || (!pilot && any(inference$n_paired > 0L))) {
    plot_context_switch_engagement(stage, figure_dir = directory,
      unavailable_reason = stats::setNames(reason, inference$endpoint))
  }
  selections <- c("all_choices", "after_omission", "after_reward")
  available <- selections[selections %in% timed$selection[is.finite(timed$median_s) & timed$label %in% choice_labels]]
  if ("all_choices" %in% available) plot_context_switch_engagement_session_cloud(stage, figure_dir = directory)
  companions <- setdiff(available, "all_choices")
  if (length(companions)) plot_context_switch_engagement_session_clouds(stage, figure_dir = directory, selections = companions)
  label <- unname(engagement_report_endpoints[inference$endpoint])
  counts <- timed[timed$selection == "all_choices", ]
  support <- tables$support[tables$support$scope == "paired" & tables$support$n_sessions > 0L, ]
  trial_support <- if (nrow(support)) c("", "#### Timed trials contributing to paired latency summaries", "",
    report_markdown_table(c("Endpoint", "Selection", "Criterion group", "Mice", "Sessions", "Timed trials per session"),
      cbind(unname(engagement_report_endpoints[support$endpoint]), gsub("_", " ", support$measure, fixed = TRUE),
        support$label, support$n_mice, support$n_sessions, sprintf("%d-%d", support$min_count, support$max_count))))
  single <- if (pilot && nrow(timed)) c("", "#### Pilot session latency in seconds", "",
    report_markdown_table(c("Selection", "Timed choices", "Median (s)", "IQR (s)"),
      cbind(unname(engagement_report_selections[timed$selection]), timed$n_timed, rerun_number(timed$median_s),
        rerun_number(timed$iqr_s))))
  c("Six distributions are plotted when paired contributors are available. Overall median is the single primary endpoint. The six secondary endpoints include the within-session omission-minus-reward contrast.",
    sprintf("%d timed choices contributed across %d scored sessions. Session summaries are averaged within mouse and criterion label before pairing.",
      sum(counts$n_timed), nrow(counts)), "",
    report_markdown_table(c("Endpoint", "Paired mice", "Mean (ms)", "Pointwise 95% CI (ms)", "Paired d_z", "Holm p (paired t)", "Availability"),
      cbind(label, inference$n_paired, rerun_number(inference$mean_difference_s * 1000),
        rerun_interval(inference$ci_lower_s * 1000, inference$ci_upper_s * 1000), rerun_number(inference$d_z),
        rerun_p(inference$p_t_holm), reason)), trial_support, single, "", "#### Sensitivity check across all seven endpoints", "",
    report_latency_holm_table(inference))
}

# Input: saved held-out tables. Returns interpretation led by the five-fold
# held-out contrast and support retained in the output tables.
rerun_heldout_text <- function(heldout) {
  inference <- heldout$split$inference
  five <- inference[inference$design == "five_fold" & inference$portion == "heldout" & inference$contrast == "average", ]
  lines <- if (nrow(heldout$session_index)) c(
    "Both shared and held-out blocks use the criterion label assigned on the split's training blocks. The five-fold held-out comparison is presented first.",
    sprintf("Five-fold held-out four-choice averages (percentage points): %s %s (%d paired mice).",
      unname(report_support_outcomes[five$outcome]), rerun_number(five$mean_pp), five$n_paired)) else
    "Held-out estimates are unavailable because no scoped session produced split results. See the coverage reasons below."
  c(lines, "Ten-fold and chronological estimates are available in the saved split inference table.")
}

# Input: saved robustness support table. Returns choice-4 blocks and distinct
# session counts for whole-session and five-fold held-out results.
rerun_choice4_markdown <- function(support) {
  cells <- report_choice4_support(support)
  if (!nrow(cells)) return("No choice-4 support was recorded for the planned comparisons.")
  result <- character()
  for (design in c("whole_session", "five_fold")) {
    rows <- cells[cells$design == design, ]
    descriptor <- if (design == "five_fold") "Five-fold held-out choice 4" else "Whole-session choice 4"
    cells_key <- expand.grid(label = choice_labels, outcome = names(report_support_outcomes), stringsAsFactors = FALSE)
    keys <- paste(rows$label, rows$outcome)
    mice <- sort(unique(rows$mouse))
    if (!length(mice)) next
    data <- t(vapply(mice, function(mouse) {
      use <- which(rows$mouse == mouse)
      index <- use[match(paste(cells_key$label, cells_key$outcome), keys[use])]
      rendered <- ifelse(is.na(rows$blocks[index]), "unavailable", sprintf("%d blocks / %d sessions", rows$blocks[index], rows$n_sessions[index]))
      c(mouse, rendered)
    }, character(5L)))
    result <- c(result, paste("####", descriptor), "", report_markdown_table(c("Mouse", paste(cells_key$label,
      unname(report_support_outcomes[cells_key$outcome]), sep = " / ")), data), "")
  }
  result
}

# Inputs: report and one rule's tables. Returns Markdown coverage rows with
# exact owner ID and reason for failed/unavailable measurements.
rerun_unavailable_rows <- function(saved, tables) {
  status <- saved$snapshot$status
  status <- status[status$status == "unavailable", ]
  labels <- tables$labels[tables$labels$label == "unavailable", ]
  heldout <- tables$heldout$session_status
  heldout <- heldout[heldout$status != "produced", ]
  latency <- tables$engagement$session_status
  latency <- latency[!is.na(latency$unavailable_reason) & nzchar(latency$unavailable_reason), ]
  choice <- tables$heldout$reference$counts
  choice <- unique(choice[choice$source_status %in% "unavailable", c("session", "outcome", "reason")])
  line <- function(session, analysis, reason) {
    if (!length(session)) return(character())
    sprintf("- `%s` (%s). %s", session, analysis, gsub("_", " ", reason, fixed = TRUE))
  }
  unique(c(line(status$session, status$analysis, status$reason), line(labels$session, "criterion label", labels$reason),
    line(choice$session, choice$outcome, choice$reason), line(heldout$session, "held-out choice", heldout$reason),
    line(latency$session, "latency", latency$unavailable_reason)))
}

# Inputs: verified per-rule numerical tables and report directory. Writes
# selected companion CSVs with the original keys, units and undefined cells.
write_rerun_panel_tables <- function(tables, directory) {
  selected <- list(choice_inference = tables$choice$inference, latency_inference = tables$engagement$inference,
    split_inference = tables$heldout$split$inference, session_points = tables$order$session_points,
    session_selections = tables$engagement$session_selections, choice4_support = report_choice4_support(tables$robustness$support),
    whole_session_choice_counts = tables$heldout$reference$counts)
  for (name in names(selected)) utils::write.csv(selected[[name]], file.path(directory, paste0(name, ".csv")), row.names = FALSE, na = "")
  invisible(NULL)
}

# Inputs: complete saved report, verified numerical comparisons and
# assembled report directory. Writes one compact comparison and all CSVs.
write_rerun_comparison <- function(saved, compared, directory) {
  reference <- saved$request$reference
  keys <- saved$request$compare
  outputs <- names(compared[[1L]])
  destination <- file.path(directory, "comparison")
  dir.create(destination)
  for (name in outputs) {
    combined <- lapply(compared, `[[`, name)
    if (name == "label_counts") combined <- lapply(seq_along(combined), function(i) {
      data.frame(compared_with = keys[i], combined[[i]])
    })
    utils::write.csv(do.call(rbind, combined), file.path(destination, paste0(name, ".csv")), row.names = FALSE, na = "")
  }
  text <- c("# Versioned criterion comparison", "", sprintf("Reference **%s**. These are descriptive comparisons between rules. Each rule retains its own paired estimate.",
    reference), "", "[Reference report](../REPORT.md)", "", sprintf("[%s](%s.csv)", gsub("_", " ", outputs), outputs))
  for (i in seq_along(keys)) {
    rows <- compared[[i]]$label_changes
    effects <- compared[[i]]$effect_comparison
    headline <- effects[(effects$design == "five_fold" & effects$portion == "heldout" & effects$contrast == "average") |
      (effects$design == "whole_session" & effects$contrast %in% c("average", "shift", "met_minus_unmet")), ]
    time <- headline$units == "seconds"
    for (field in c("mean_difference", "ci_lower", "ci_upper")) headline[[field]][time] <- headline[[field]][time] * 1000
    headline$units[time] <- "milliseconds"
    text <- c(text, "", paste("##", keys[i]), "", sprintf("%d session labels changed.", nrow(rows)),
      if (nrow(rows)) report_markdown_table(c("Mouse", "Session", "Reference label", "Alternative label"),
        as.matrix(rows[c("mouse", "session", "reference_label", "alternative_label")])), "",
      report_markdown_table(c("Endpoint", "Design", "Portion", "Rule", "Support", "Paired mice", "Effect", "Units", "Pointwise 95% CI"),
        cbind(gsub("_", " ", headline$endpoint), gsub("_", " ", headline$design), headline$portion,
          paste(headline$rule_id, headline$rule_version, sep = "@"), headline$support_basis, headline$n_paired,
          rerun_number(headline$mean_difference), headline$units, rerun_interval(headline$ci_lower, headline$ci_upper))))
  }
  writeLines(text, file.path(destination, "REPORT.md"))
  invisible(NULL)
}
