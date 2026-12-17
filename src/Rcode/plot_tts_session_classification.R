# Read expanded classification outputs and report session evidence and history.
.classification_plot_file <- NULL
.classification_plot_frame <- NULL
for (.classification_plot_frame in rev(sys.frames())) {
  if (!is.null(.classification_plot_frame$ofile)) {
    .classification_plot_file <- .classification_plot_frame$ofile
    break
  }
}
if (is.null(.classification_plot_file)) {
  .classification_plot_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.classification_plot_file)) {
    .classification_plot_file <- gsub("~+~", " ", .classification_plot_file, fixed = TRUE)
  }
}
.classification_plot_file <- normalizePath(.classification_plot_file, mustWork = TRUE)
source(file.path(dirname(.classification_plot_file), "run_tts_session_classification.R"), local = TRUE)
rm(.classification_plot_frame)

classification_groups <- c("criterion-met", "criterion-unmet", "unavailable")
classification_group_names <- c("Higher performance", "Lower performance", "Unavailable")
classification_group_colors <- c("#246E9C", "#BE5F27", "#686C73")

# Inputs: saved expanded classifier path and logical opt-in to its versioned
# registry. Returns the verified evidence, rule labels and run identities.
read_classification_report <- function(run_dir, allow_versioned = FALSE) {
  files <- c("sessions.rds", "labels.rds", "metadata.rds")
  marker <- readRDS(file.path(run_dir, "complete.rds"))
  if (!all(files %in% names(marker$output_sha256)) ||
      !identical(marker$output_sha256[files], tts_cv_sha256(run_dir, files))) {
    stop("Expanded classification inputs are missing from the marker or their checksums changed.", call. = FALSE)
  }
  metadata <- readRDS(file.path(run_dir, "metadata.rds"))
  if (!identical(metadata$cache_key, marker$cache_key)) stop("Classification completion identity changed.")
  sessions <- readRDS(file.path(run_dir, "sessions.rds"))
  labels <- readRDS(file.path(run_dir, "labels.rds"))
  keys <- c("mouse", "session")
  fields <- c(keys, "label", "agreement", "session_order", "session_date", names(classification_feature_names()))
  classification_columns(sessions, fields, "expanded sessions")
  classification_columns(labels, c(keys, "rule_id", "rule_version", "label", "slope_pass", "intercept_pass",
                                    "spread_pass", "failure_combination", "reason"), "expanded labels")
  primary <- labels[labels$rule_id == metadata$rule_id & labels$rule_version == metadata$rule_version, ]
  rules <- unique(labels[c("rule_id", "rule_version")])
  expected <- if (allow_versioned && !is.null(metadata$rules)) {
    validate_tts_rules(metadata$rules)[c("rule_id", "rule_version")]
  } else tts_expanded_session_rules()[c("rule_id", "rule_version")]
  n_rules <- nrow(expected)
  if (!nrow(sessions) || anyDuplicated(sessions[keys]) || anyDuplicated(sessions[c("mouse", "session_order")]) ||
      nrow(rules) != n_rules || nrow(merge(rules, expected)) != n_rules ||
      anyDuplicated(labels[c(keys, "rule_id", "rule_version")]) ||
      nrow(merge(sessions[keys], labels, by = keys)) != n_rules * nrow(sessions) ||
      nrow(labels) != n_rules * nrow(sessions) || any(!labels$label %in% classification_groups) ||
      any(!sessions$agreement %in% c("all_met", "all_unmet", "mixed", "unavailable")) ||
      anyNA(sessions$session_order) || anyNA(sessions$session_date)) stop("Invalid expanded classification keys.")
  observed <- merge(sessions[c(keys, "label")], primary[c(keys, "label")], by = keys)
  if (nrow(observed) != nrow(sessions) || !identical(observed$label.x, observed$label.y)) {
    stop("Primary labels disagree between the saved classification tables.", call. = FALSE)
  }
  list(sessions = sessions[order(sessions$mouse, sessions$session_order), ], labels = labels,
       metadata = metadata, marker_sha256 = tts_cv_sha256(run_dir, "complete.rds")[[1L]])
}

# Input: none. Returns feature IDs mapped to figure labels with physical units.
classification_feature_names <- function() {
  c(B = "Reward slope (choices per prior reward)", A = "Equal-side intercept (choices)",
    residual_iqr = "Residual IQR (choices)", residual_sd = "Residual SD (choices)",
    residual_mad_raw = "Residual MAD (choices)", pct_tts_gt5 = "Blocks with TTS > 5 (%)",
    median_tts = "Observed median TTS (choices)", p90_tts = "Observed 90th percentile (choices)",
    observed_iqr = "Observed IQR (choices)", observed_mad_raw = "Observed MAD (choices)")
}

# Input: ordered session evidence. Return one row per session/feature carrying
# the original numerical value and a line segment that respects missing values.
classification_feature_rows <- function(sessions) {
  fields <- c("mouse", "session", "session_date", "session_order", "label", "agreement")
  features <- classification_feature_names()
  do.call(rbind, lapply(names(features), function(feature) {
    data <- sessions[fields]
    data$feature <- feature
    data$feature_name <- factor(features[[feature]], levels = unname(features))
    data$value <- sessions[[feature]]
    data$segment <- NA_integer_
    data$days_since_previous_recorded <- NA_integer_
    for (rows in split(seq_len(nrow(data)), data$mouse)) {
      available <- is.finite(data$value[rows])
      adjacent <- c(FALSE, diff(data$session_order[rows]) == 1L)
      segment <- cumsum(!available | !c(FALSE, head(available, -1L)) | !adjacent)
      data$segment[rows[available]] <- segment[available]
      days <- c(NA_integer_, as.integer(diff(as.Date(data$session_date[rows]))))
      data$days_since_previous_recorded[rows] <- ifelse(adjacent, days, NA_integer_)
    }
    data
  }))
}

# Input: long feature rows. Return met and unmet means and support per mouse and
# feature, and the paired difference in the feature's displayed units.
classification_paired_features <- function(features) {
  groups <- split(features, list(features$mouse, features$feature), drop = TRUE)
  do.call(rbind, lapply(groups, function(data) {
    met <- data$value[data$label == "criterion-met" & is.finite(data$value)]
    unmet <- data$value[data$label == "criterion-unmet" & is.finite(data$value)]
    mean_met <- if (length(met)) mean(met) else NA_real_
    mean_unmet <- if (length(unmet)) mean(unmet) else NA_real_
    data.frame(mouse = data$mouse[1L], feature = data$feature[1L], n_met = length(met), n_unmet = length(unmet),
               mean_met = mean_met, mean_unmet = mean_unmet, difference = mean_met - mean_unmet)
  }))
}

# Input: one support row per session. Returns block counts and reward coverage
# summarized by primary label at the cohort and mouse levels. Reward coverage
# is a count of distinct previous-reward values per side within a session.
classification_support_summary <- function(support) {
  basic <- intersect(c("n_original", "n_eligible", "n_excluded", "n_invalid_tts", "left_n_blocks", "right_n_blocks"),
                     names(support))
  coverage <- intersect(c("left_n_distinct_nrew", "right_n_distinct_nrew"), names(support))
  extrapolation <- intersect(c("left_intercept_extrapolated", "right_intercept_extrapolated"), names(support))
  result <- lapply(c("all", unique(support$mouse)), function(mouse) {
    scope <- if (mouse == "all") "cohort" else "mouse"
    do.call(rbind, lapply(classification_groups, function(label) {
      rows <- support[support$label == label & (scope == "cohort" | support$mouse == mouse), ]
      summary <- data.frame(scope = scope, mouse = mouse, label = label, n_sessions = nrow(rows))
      for (field in basic) {
        available <- rows[[field]][is.finite(rows[[field]])]
        summary[[field]] <- if (length(available)) sum(available) else NA_integer_
        summary[[paste0("n_sessions_with_", field)]] <- length(available)
      }
      for (field in coverage) summary[[paste0("median_", field)]] <- stats::median(rows[[field]], na.rm = TRUE)
      for (field in extrapolation) {
        summary[[paste0("n_", field)]] <- sum(rows[[field]] %in% TRUE)
        summary[[paste0("n_sessions_with_", field)]] <- sum(!is.na(rows[[field]]))
      }
      summary
    }))
  })
  do.call(rbind, result)
}

# Inputs: cohort evidence and all seven labels. Returns descriptive tables of
# session features, group membership, threshold failures, agreement, and changes.
classification_report_tables <- function(sessions, labels) {
  features <- classification_feature_rows(sessions)
  paired <- classification_paired_features(features)
  cohort <- do.call(rbind, lapply(split(paired, paired$feature), function(data) {
    values <- data$difference[is.finite(data$difference)]
    data.frame(feature = data$feature[1L], n_paired_mice = length(values),
               mean_difference = if (length(values)) mean(values) else NA_real_)
  }))
  primary <- labels[labels$rule_id == "fitted_primary", ]
  keys <- c("mouse", "session")
  alternate <- labels[labels$rule_id != "fitted_primary", ]
  transitions <- merge(alternate, primary[c(keys, "label", "reason", "slope_pass", "intercept_pass", "spread_pass")],
                       by = keys, suffixes = c("_alternate", "_primary"))
  names(transitions)[names(transitions) == "label_primary"] <- "primary_label"
  names(transitions)[names(transitions) == "label_alternate"] <- "alternate_label"
  alternate_rules <- sort(unique(alternate$rule_id))
  failures <- c("slope", "intercept", "spread", "slope+intercept", "slope+spread", "intercept+spread", "slope+intercept+spread")
  cutoff <- tts_primary_session_rule()
  exposure_cutoffs <- data.frame(feature = c("B", "B", "A", "residual_iqr"),
    cutoff = c(-cutoff$abs_slope_lt, cutoff$abs_slope_lt, cutoff$intercept_le, cutoff$residual_iqr_le))
  count_by_scope <- lapply(c("all", unique(sessions$mouse)), function(mouse) {
    scope <- if (mouse == "all") "cohort" else "mouse"
    in_scope <- function(table) table[scope == "cohort" | table$mouse == mouse, ]
    current <- in_scope(sessions)
    primary_current <- in_scope(primary)
    fail <- primary_current$failure_combination[primary_current$label == "criterion-unmet"]
    if (anyNA(fail) || any(!fail %in% failures)) stop("Invalid primary failure combinations.")
    state_levels <- c("all_met", "all_unmet", "mixed", "unavailable")
    paired_roles <- in_scope(transitions)
    failure_counts <- as.data.frame(table(failure_combination = factor(fail, failures)), responseName = "n_sessions")
    agreement_counts <- as.data.frame(table(agreement = factor(current$agreement, state_levels)), responseName = "n_sessions")
    rule_transitions <- as.data.frame(table(rule_id = factor(paired_roles$rule_id, alternate_rules),
      primary_label = factor(paired_roles$primary_label, classification_groups),
      alternate_label = factor(paired_roles$alternate_label, classification_groups)), responseName = "n_sessions")
    list(failure_counts = transform(failure_counts, scope = scope, mouse = mouse,
                                    n_unavailable = sum(current$label == "unavailable")),
         agreement_counts = transform(agreement_counts, scope = scope, mouse = mouse),
         rule_transitions = transform(rule_transitions, scope = scope, mouse = mouse))
  })
  exposure_groups <- do.call(rbind, lapply(split(sessions, sessions$mouse), function(data) {
    do.call(rbind, lapply(classification_groups, function(label) {
      order <- data$session_order[data$label == label]
      data.frame(mouse = data$mouse[1L], label = label, n_sessions = length(order),
                 median_session_order = if (length(order)) stats::median(order) else NA_real_)
    }))
  }))
  disagreements <- transitions[transitions$primary_label != transitions$alternate_label, ]
  support_columns <- c(keys, "label", "n_eligible", "n_invalid_tts", "n_original", "n_excluded", "last_block_ix",
    "n_immediate_correct", "truncation", "task_contingencies", "fit_status", "reason", "warnings",
    grep("^(left_|right_)", names(sessions), value = TRUE))
  support <- sessions[intersect(support_columns, names(sessions))]
  tables <- lapply(names(count_by_scope[[1L]]), function(name) do.call(rbind, lapply(count_by_scope, `[[`, name)))
  names(tables) <- names(count_by_scope[[1L]])
  c(tables, list(exposure_groups = exposure_groups, session_support = support,
    support_summary = classification_support_summary(support), exposure_cutoffs = exposure_cutoffs,
    exposure_source = features[features$feature %in% exposure_cutoffs$feature, ], feature_source = features,
    rule_disagreements = merge(disagreements, sessions, by = keys, all.x = TRUE),
    paired_feature_differences = paired, cohort_feature_differences = cohort))
}

# Input: session evidence. Returns one row per session/pair in original units,
# with the applicable threshold values and identity-guide flag for each panel.
classification_relationship_rows <- function(sessions) {
  cutoff <- tts_primary_session_rule()
  rules <- tts_expanded_session_rules()
  slow <- rules$spread_limit[match(c("slow_15", "slow_18"), rules$rule_id)]
  pairs <- data.frame(x = c("B", "B", "A", "residual_iqr", "A", "residual_iqr", "residual_mad_raw"),
    y = c("A", "residual_iqr", "residual_iqr", "pct_tts_gt5", "median_tts", "observed_iqr", "observed_mad_raw"),
    title = c("Slope vs. intercept", "Slope vs. residual IQR", "Intercept vs. residual IQR",
              "Residual IQR vs. slow-switch percentage", "Intercept vs. observed median",
              "Residual vs. observed IQR", "Residual vs. observed MAD"),
    x_lower = c(rep(-cutoff$abs_slope_lt, 2L), rep(NA_real_, 5L)),
    x_upper = c(rep(cutoff$abs_slope_lt, 2L), cutoff$intercept_le, cutoff$residual_iqr_le,
                cutoff$intercept_le, cutoff$residual_iqr_le, NA_real_),
    y_upper = c(cutoff$intercept_le, cutoff$residual_iqr_le, cutoff$residual_iqr_le, slow[1L],
                cutoff$intercept_le, cutoff$residual_iqr_le, NA_real_),
    y_alternate = c(rep(NA_real_, 3L), slow[2L], rep(NA_real_, 3L)),
    matched = seq_len(7L) > 4L)
  do.call(rbind, lapply(seq_len(nrow(pairs)), function(index) {
    pair <- pairs[index, ]
    data <- sessions[c("mouse", "session", "label")]
    cbind(data, pair[rep(1L, nrow(data)), ], x_value = sessions[[pair$x]], y_value = sessions[[pair$y]])
  }))
}

# Input: none. Returns the light-background theme shared by the report panels.
classification_plot_theme <- function() {
  ggplot2::theme_bw(base_size = 12) + ggplot2::theme(
    axis.text = ggplot2::element_text(color = "black"), legend.position = "bottom",
    plot.title = ggplot2::element_text(face = "bold"), panel.grid.minor = ggplot2::element_blank(),
    plot.caption = ggplot2::element_text(hjust = 0), panel.spacing = grid::unit(1, "lines"))
}

# Input: none. Returns the scale mapping saved classification labels to colors.
classification_color_scale <- function() {
  ggplot2::scale_color_manual(values = stats::setNames(classification_group_colors, classification_groups),
    breaks = classification_groups, labels = classification_group_names, limits = classification_groups, drop = FALSE)
}

# Input: one mouse's session evidence, matching trajectory rows and cutoffs.
# Returns four ggplots sharing the recorded-order x axis, with label and feature
# points in order and separate markers for rule disagreement and calendar gaps.
classification_training_panels <- function(sessions, exposure, cutoffs) {
  limit <- range(sessions$session_order) + c(-.5, .5)
  ticks <- pretty(sessions$session_order, n = 7L)
  ticks <- unique(round(ticks[ticks >= min(sessions$session_order) & ticks <= max(sessions$session_order)]))
  if (nrow(sessions) == 1L) ticks <- sessions$session_order
  order_scale <- ggplot2::scale_x_continuous(limits = limit, breaks = ticks, expand = c(0, 0))
  common <- classification_plot_theme() + ggplot2::theme(plot.margin = ggplot2::margin(4, 10, 4, 8))
  label_data <- exposure[exposure$feature == "B", ]
  gaps <- label_data[!is.na(label_data$days_since_previous_recorded) & label_data$days_since_previous_recorded > 1L, ]
  label_plot <- ggplot2::ggplot(label_data, ggplot2::aes(session_order, 0)) +
    ggplot2::geom_vline(data = gaps, ggplot2::aes(xintercept = session_order - .5),
      color = "grey65", linetype = "dotted") +
    ggplot2::geom_point(ggplot2::aes(color = label), size = 3, show.legend = TRUE) +
    ggplot2::geom_point(data = label_data[label_data$agreement == "mixed", ],
      shape = 1, size = 4.7, stroke = 0.7, color = "black") +
    classification_color_scale() + order_scale + ggplot2::scale_y_continuous(breaks = NULL) +
    ggplot2::labs(title = "Session performance label", x = NULL, y = NULL, color = NULL) +
    common + ggplot2::theme(panel.grid = ggplot2::element_blank(), axis.text.x = ggplot2::element_blank(),
      axis.ticks.x = ggplot2::element_blank(), legend.position = "top")
  feature_plots <- lapply(c("B", "A", "residual_iqr"), function(feature) {
    values <- exposure[exposure$feature == feature & is.finite(exposure$value), ]
    line_rows <- !is.na(values$segment) & (duplicated(values$segment) | duplicated(values$segment, fromLast = TRUE))
    feature_cutoffs <- cutoffs$cutoff[cutoffs$feature == feature]
    current <- ggplot2::ggplot(values, ggplot2::aes(session_order, value)) +
      ggplot2::geom_hline(yintercept = feature_cutoffs, color = "grey40", linetype = "dashed") +
      ggplot2::geom_vline(data = gaps, ggplot2::aes(xintercept = session_order - .5),
        color = "grey65", linetype = "dotted") +
      ggplot2::geom_line(data = values[line_rows, ], ggplot2::aes(group = segment), color = "grey55") +
      ggplot2::geom_point(ggplot2::aes(color = label), size = 2.6) + classification_color_scale() + order_scale +
      ggplot2::labs(title = classification_feature_names()[[feature]], x = NULL, y = NULL) +
      common + ggplot2::theme(legend.position = "none")
    if (feature == "residual_iqr") current <- current + ggplot2::labs(x = "Recorded session order")
    current
  })
  c(list(label_plot), feature_plots)
}

# Inputs: ggplots in reading order, output PNG path, headline and caption,
# column count, panel heights and optional aligned x axes. Returns NULL.
write_classification_grid <- function(plots, path, title, caption, columns, panel_heights, align = FALSE) {
  grDevices::png(path, width = if (columns == 1L) 12 else 13, height = 8.8, res = 150, units = "in", bg = "white")
  on.exit(grDevices::dev.off(), add = TRUE)
  panel_count <- ceiling(length(plots) / columns)
  height <- grid::unit(c(.45, panel_heights, .72), c("in", rep("null", panel_count), "in"))
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(panel_count + 2L, columns, heights = height)))
  grid::grid.text(title, gp = grid::gpar(fontsize = 16, fontface = "bold"),
                  vp = grid::viewport(layout.pos.row = 1L, layout.pos.col = seq_len(columns)))
  grobs <- lapply(plots, ggplot2::ggplotGrob)
  if (align) {
    width <- do.call(grid::unit.pmax, lapply(grobs, `[[`, "widths"))
    grobs <- lapply(grobs, function(panel) { panel$widths <- width; panel })
  }
  for (index in seq_along(grobs)) {
    grid::pushViewport(grid::viewport(layout.pos.row = (index - 1L) %/% columns + 2L,
                                       layout.pos.col = (index - 1L) %% columns + 1L))
    grid::grid.draw(grobs[[index]])
    grid::popViewport()
  }
  grid::grid.text(paste(strwrap(caption, width = 135), collapse = "\n"),
    x = grid::unit(.03, "npc"), just = "left", gp = grid::gpar(fontsize = 9),
    vp = grid::viewport(layout.pos.row = panel_count + 2L, layout.pos.col = seq_len(columns)))
  invisible(NULL)
}

# Inputs: feature rows, cutoff table and export path. Returns the saved
# distribution figure path with points per mouse/session and primary group.
write_classification_feature_plot <- function(features, cutoffs, path) {
  cutoffs$feature_name <- factor(classification_feature_names()[cutoffs$feature],
                                 levels = levels(features$feature_name))
  plot <- ggplot2::ggplot(features, ggplot2::aes(value, mouse, color = label)) +
    ggplot2::geom_vline(data = cutoffs, ggplot2::aes(xintercept = cutoff), color = "grey45", linetype = "dashed") +
    ggplot2::geom_point(ggplot2::aes(shape = label), position = ggplot2::position_jitter(width = 0, height = .12, seed = 0),
                        alpha = .8, size = 1.9, na.rm = TRUE) +
    classification_color_scale() + ggplot2::scale_shape_manual(values = c(16, 17, 4), limits = classification_groups,
      labels = classification_group_names, drop = FALSE) +
    ggplot2::facet_wrap(~feature_name, scales = "free_x", ncol = 3L) +
    ggplot2::labs(title = "Session performance features", x = NULL, y = "Mouse", shape = NULL, color = NULL,
      caption = "Each point is one recorded session with a value for that feature. Dashed lines mark primary cutoffs.") +
    classification_plot_theme()
  ggplot2::ggsave(path, plot = plot, width = 13, height = 10, dpi = 150, bg = "white")
}

# Input: values for one feature pair, with units and cutoff columns. Returns
# a scatterplot; matched fitted/observed plots use the same limits on both axes.
classification_relationship_panel <- function(data) {
  plot <- ggplot2::ggplot(data, ggplot2::aes(x_value, y_value, color = label)) +
    ggplot2::geom_point(na.rm = TRUE, size = 2.25, alpha = .8) + classification_color_scale() +
    ggplot2::labs(title = data$title[1L], x = classification_feature_names()[[data$x[1L]]],
                  y = classification_feature_names()[[data$y[1L]]], color = NULL) + classification_plot_theme()
  x_cuts <- na.omit(c(data$x_lower[1L], data$x_upper[1L]))
  if (length(x_cuts)) plot <- plot + ggplot2::geom_vline(xintercept = x_cuts, linetype = "dashed", color = "grey45")
  if (is.finite(data$y_upper[1L])) plot <- plot + ggplot2::geom_hline(yintercept = data$y_upper[1L], linetype = "dashed", color = "grey45")
  if (is.finite(data$y_alternate[1L])) plot <- plot + ggplot2::geom_hline(yintercept = data$y_alternate[1L], linetype = "dotted", color = "grey45")
  if (data$matched[1L]) {
    values <- c(data$x_value, data$y_value, x_cuts, data$y_upper[1L])
    bounds <- range(c(0, values[is.finite(values)]))
    if (diff(bounds) == 0) bounds <- c(0, 1)
    plot <- plot + ggplot2::geom_abline(slope = 1, intercept = 0, color = "grey65") +
      ggplot2::coord_fixed(xlim = bounds, ylim = bounds)
  }
  plot
}

# Inputs: primary failure counts with one row per scope/pattern and export path.
# Returns the PNG path for the overall and per-mouse frequency panels.
write_classification_failure_plot <- function(failures, path) {
  labels <- c("Slope", "Intercept", "Residual IQR", "Slope + intercept", "Slope + IQR", "Intercept + IQR", "All three")
  failures$condition <- factor(failures$failure_combination, levels = levels(failures$failure_combination), labels = labels)
  none <- unique(failures[c("mouse", "n_unavailable")])
  caption <- sprintf("Each bar counts sessions with the exact combination shown. Unavailable labels across the cohort: %d.",
                     none$n_unavailable[none$mouse == "all"])
  plot <- ggplot2::ggplot(failures, ggplot2::aes(n_sessions, condition)) +
    ggplot2::geom_col(fill = classification_group_colors[2L]) +
    ggplot2::facet_wrap(~mouse, ncol = 3L) +
    ggplot2::labs(title = "Which primary checks failed together", x = "Sessions", y = NULL, caption = caption) +
    classification_plot_theme()
  ggplot2::ggsave(path, plot = plot, width = 12, height = max(5, 2.4 * ceiling(nrow(none) / 3L)), dpi = 150, bg = "white")
}

# Input: completed expanded classification directory (metadata, RDS tables and
# completion marker). Returns a new timestamped report directory with PNGs,
# source CSVs, summary, archived source, log, and output hashes. No models refit.
plot_tts_session_classification <- function(run_dir) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required to render classification figures.")
  run_dir <- absolute_tts_cv_path(run_dir, must_exist = TRUE)
  saved <- read_classification_report(run_dir)
  start <- proc.time()[["elapsed"]]
  report <- new_classification_directory(file.path(run_dir, "figures"))
  log <- file.path(report, "report.log")
  writeLines(c(paste("Started", format(Sys.time(), usetz = TRUE)), paste("Input", run_dir),
               paste("Sessions", paste(saved$sessions$session, collapse = ", "))), log)
  tryCatch({
    tables <- classification_report_tables(saved$sessions, saved$labels)
    tables$relationships_source <- classification_relationship_rows(saved$sessions)
    for (name in names(tables)) {
      utils::write.csv(tables[[name]], file.path(report, paste0(name, ".csv")), row.names = FALSE, na = "")
    }
    for (mouse in unique(saved$sessions$mouse)) {
      session <- saved$sessions[saved$sessions$mouse == mouse, ]
      exposure <- tables$exposure_source[tables$exposure_source$mouse == mouse, ]
      plots <- classification_training_panels(session, exposure, tables$exposure_cutoffs)
      coverage <- sprintf(ngettext(nrow(session), "%d recorded session in this view.", "%d recorded sessions in this view."), nrow(session))
      caption <- paste(coverage, "Outlined points mark mixed labels across the four original rules.",
        "Dashed horizontal lines mark primary cutoffs. Dotted vertical lines mark more than one calendar day between recorded sessions.",
        "Recorded order approximates task exposure.")
      write_classification_grid(plots, file.path(report, paste0("training_history_", mouse, ".png")),
        paste(mouse, "training history"), caption, 1L, c(.64, 1, 1, 1), align = TRUE)
    }
    write_classification_feature_plot(tables$feature_source, tables$exposure_cutoffs, file.path(report, "session_features.png"))
    pairs <- tables$relationships_source
    relationship_panels <- lapply(split(pairs, factor(pairs$title, levels = unique(pairs$title))), classification_relationship_panel)
    write_classification_grid(relationship_panels[1:4], file.path(report, "fitted_relationships.png"),
      "Fitted features and slow switches", paste("Points represent individual sessions. Dashed guides mark primary cutoffs on fitted features.",
        "The slow-switch panel marks the 15% (dashed) and 18% (dotted) limits."),
      2L, c(1, 1))
    write_classification_grid(relationship_panels[5:7], file.path(report, "fitted_observed.png"),
      "Fitted and observed TTS features", paste("Each panel uses matching axes for fitted and observed values. The diagonal marks equality.",
        "The dashed lines show the primary fitted cutoffs and comparable observed cutoffs."), 2L, c(1, 1))
    write_classification_failure_plot(tables$failure_counts, file.path(report, "failure_combinations.png"))

    source_names <- c(tts_cv_source_names(), "run_tts_session_classification.R", "tts_session_classification.R",
                      basename(.classification_plot_file))
    sources <- tts_cv_sha256(dirname(.classification_plot_file), source_names)
    snapshot_tts_cv_sources(report, sources)
    metadata <- list(generator = "plot_tts_session_classification", version = "1", source_run = run_dir,
      source_marker_sha256 = saved$marker_sha256, source_sha256 = sources, seed = 0L,
      jitter_seed_scope = "feature display only", r_version = R.version.string,
      ggplot2_version = as.character(utils::packageVersion("ggplot2")), scope = saved$metadata$scope)
    save_tts_cv_rds(metadata, file.path(report, "metadata.rds"))
    counts <- table(factor(saved$sessions$label, levels = classification_groups))
    mice <- length(unique(saved$sessions$mouse))
    writeLines(c("# Session classification and training history", "",
      sprintf("The working fitted rule classified %d sessions as higher performance, %d as lower performance, and %d as unavailable across %d mice.",
              counts[[1L]], counts[[2L]], counts[[3L]], mice),
      "Recorded session order approximates task exposure. Calendar gaps show spacing between available records.",
      "Paired feature summaries compare the mean higher- and lower-performance sessions within each supported mouse.",
      "The fitted and observed-time rule comparisons use the same fitted reward slope. The scatterplots compare their different location and spread measures.",
      if (all(tables$cohort_feature_differences$n_paired_mice == 0L)) "This view has no mice with both performance groups.",
      "", "## Sessions", "", paste0("- ", saved$sessions$session), "", "## Scripts", "", paste0("- scripts/", source_names)),
      file.path(report, "SUMMARY.md"))
    cat(sprintf("Completed in %.2f seconds\n", proc.time()[["elapsed"]] - start), file = log, append = TRUE)
    outputs <- list.files(report, recursive = TRUE)
    save_tts_cv_rds(list(metadata = metadata, output_sha256 = tts_cv_sha256(report, outputs)), file.path(report, "complete.rds"))
  }, error = function(failure) {
    cat("Report failed:", conditionMessage(failure), "\n", file = log, append = TRUE)
    stop(failure)
  })
  report
}

# Input: command-line arguments --run-dir PATH. Prints the new report directory.
main_tts_session_classification_report <- function(arguments = commandArgs(TRUE)) {
  if (length(arguments) != 2L || arguments[[1L]] != "--run-dir") {
    stop("Usage: Rscript plot_tts_session_classification.R --run-dir PATH", call. = FALSE)
  }
  cat(plot_tts_session_classification(arguments[[2L]]), "\n", sep = "")
}

if (sys.nframe() == 0L) main_tts_session_classification_report()
