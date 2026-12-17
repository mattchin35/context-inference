# Build figures and a companion support table from a completed E3 run.
.engagement_report_file <- NULL
.engagement_report_frame <- NULL
for (.engagement_report_frame in rev(sys.frames())) {
  if (!is.null(.engagement_report_frame$ofile)) {
    .engagement_report_file <- .engagement_report_frame$ofile
    break
  }
}
if (is.null(.engagement_report_file)) {
  .engagement_report_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.engagement_report_file)) {
    .engagement_report_file <- gsub("~+~", " ", .engagement_report_file, fixed = TRUE)
  }
}
.engagement_report_file <- normalizePath(.engagement_report_file, mustWork = TRUE)
.engagement_report_dir <- dirname(.engagement_report_file)
source(file.path(.engagement_report_dir, "run_context_switch_engagement.R"), local = TRUE)
source(file.path(.engagement_report_dir, "plot_tts_session_classification.R"), local = TRUE)
rm(.engagement_report_frame)

engagement_report_endpoints <- c(
  overall_median = "All choices: median",
  overall_iqr = "All choices: IQR",
  first_correct = "First correct choice",
  after_reward = "After reward",
  after_omission = "After omission",
  after_incorrect = "After incorrect choice",
  post_omission_minus_reward = "Omission minus reward"
)

engagement_report_selections <- c(
  all_choices = "All choices",
  first_choice = "First unassisted choice",
  first_correct = "First correct choice",
  after_first_correct = "Choice after first correct",
  after_reward = "After reward",
  after_omission = "After omission",
  after_incorrect = "After incorrect choice",
  side_switch = "Side switch",
  side_repeat = "Side repeat"
)

engagement_endpoint_support_measure <- c(
  overall_median = "all_choices", overall_iqr = "all_choices", first_correct = "first_correct",
  after_reward = "after_reward", after_omission = "after_omission", after_incorrect = "after_incorrect"
)

# Input: one completed E3 run directory containing CSV tables, metadata.rds,
# and complete.rds. Returns the verified metadata and five saved data frames.
# Latency fields are seconds; count fields are trials, sessions, or mice.
read_engagement_report_run <- function(run_dir) {
  if (!is.character(run_dir) || length(run_dir) != 1L || is.na(run_dir) || !dir.exists(run_dir)) {
    stop("run_dir must be one existing completed run directory.", call. = FALSE)
  }
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  table_names <- c("session_selections", "session_counts", "mouse_differences", "inference", "support")
  table_files <- paste0(table_names, ".csv")
  if (!all(file.exists(file.path(run_dir, c(table_files, "metadata.rds", "complete.rds"))))) {
    stop("The run directory is missing required E3 report files.", call. = FALSE)
  }
  metadata <- readRDS(file.path(run_dir, "metadata.rds"))
  marker <- readRDS(file.path(run_dir, "complete.rds"))
  if (is.null(metadata$cache_key) || !identical(metadata$cache_key, marker$cache_key) ||
      !all(table_files %in% names(marker$output_sha256)) ||
      !identical(marker$output_sha256[table_files], tts_cv_sha256(run_dir, table_files)) ||
      !identical(metadata$units$latency, "seconds")) {
    stop("Engagement run files are incomplete, changed, or have unknown latency units.", call. = FALSE)
  }
  tables <- lapply(file.path(run_dir, table_files), utils::read.csv, stringsAsFactors = FALSE,
                   check.names = FALSE)
  names(tables) <- table_names
  required_columns <- list(
    session_selections = c("mouse", "session", "selection", "n_timed", "median_s", "iqr_s", "label"),
    session_counts = c("mouse", "session", "n_attempts", "n_uncoded", "n_no_choice", "n_incomplete",
                       "n_manual_reward", "manual_reward_denominator", "manual_reward_fraction",
                       "n_post_omission", "n_post_reward", "label"),
    mouse_differences = c("mouse", "endpoint", "mean_met_s", "mean_unmet_s", "n_met", "n_unmet", "difference_s"),
    inference = c("endpoint", "n_paired"),
    support = c("scope", "label", "measure", "n_sessions", "total_count", "median_count", "min_count", "max_count")
  )
  for (table_name in names(required_columns)) {
    if (!all(required_columns[[table_name]] %in% names(tables[[table_name]]))) {
      stop("Invalid columns in ", table_name, ".csv.", call. = FALSE)
    }
  }
  scope <- metadata$scope$type
  if (!scope %in% c("session", "cohort")) stop("Unsupported engagement run scope.", call. = FALSE)
  list(run_dir = run_dir, scope = scope, metadata = metadata, tables = tables)
}

# Input: verified saved tables. Returns one row per mouse, selected endpoint,
# and label. Only mice with both criterion groups are retained per endpoint;
# mouse means are equally weighted. Values and units are seconds.
engagement_report_overview <- function(run) {
  differences <- run$tables$mouse_differences
  endpoints <- names(engagement_report_endpoints)[1:6]
  differences <- differences[differences$endpoint %in% endpoints & is.finite(differences$difference_s), , drop = FALSE]
  if (!nrow(differences)) {
    return(data.frame(mouse = character(), endpoint = character(), label = character(), value_s = numeric(),
                      n_sessions = integer(), n_paired_mice = integer()))
  }
  overview <- data.frame(
    mouse = rep(differences$mouse, 2L),
    endpoint = rep(differences$endpoint, 2L),
    label = rep(c("criterion-met", "criterion-unmet"), each = nrow(differences)),
    value_s = c(differences$mean_met_s, differences$mean_unmet_s),
    n_sessions = c(differences$n_met, differences$n_unmet),
    stringsAsFactors = FALSE
  )
  overview
}

# Input: verified session_counts and support tables. Returns one row per label
# and selection, with median [min-max] timed trials plus disjoint trial-status
# totals and manual reward numerator/denominator. Counts are trials.
engagement_report_companion_table <- function(run) {
  support <- run$tables$support
  selection_rows <- support[support$scope == "descriptive" & support$measure %in% names(engagement_report_selections), , drop = FALSE]
  selection_rows$selection <- selection_rows$measure
  selection_rows$selection_name <- unname(engagement_report_selections[selection_rows$selection])
  counts <- run$tables$session_counts
  labels <- unique(c("criterion-met", "criterion-unmet", as.character(counts$label)))
  totals <- do.call(rbind, lapply(labels, function(label) {
    rows <- counts[counts$label == label, , drop = FALSE]
    if (run$scope == "cohort") {
      paired <- support[support$scope == "paired" & support$endpoint == "post_omission_minus_reward" &
                        support$label == label, , drop = FALSE]
      n_post_omission <- sum(paired$total_count[paired$measure == "n_post_omission"], na.rm = TRUE)
      n_post_reward <- sum(paired$total_count[paired$measure == "n_post_reward"], na.rm = TRUE)
    } else {
      n_post_omission <- sum(rows$n_post_omission, na.rm = TRUE)
      n_post_reward <- sum(rows$n_post_reward, na.rm = TRUE)
    }
    data.frame(label = label,
      n_attempts = sum(rows$n_attempts, na.rm = TRUE),
      n_uncoded = sum(rows$n_uncoded, na.rm = TRUE),
      n_no_choice = sum(rows$n_no_choice, na.rm = TRUE),
      n_incomplete = sum(rows$n_incomplete, na.rm = TRUE),
      n_manual_reward = sum(rows$n_manual_reward, na.rm = TRUE),
      manual_reward_denominator = sum(rows$manual_reward_denominator, na.rm = TRUE),
      n_post_omission = n_post_omission,
      n_post_reward = n_post_reward, stringsAsFactors = FALSE)
  }))
  result <- merge(selection_rows[c("label", "selection", "selection_name", "n_sessions", "median_count", "min_count", "max_count")],
                  totals, by = "label", all = TRUE, sort = FALSE)
  if (run$scope == "session") result <- result[result$n_sessions > 0L, , drop = FALSE]
  result$manual_reward_fraction <- ifelse(result$manual_reward_denominator > 0,
                                            result$n_manual_reward / result$manual_reward_denominator, NA_real_)
  result$label <- factor(result$label, levels = c("criterion-met", "criterion-unmet", "unavailable"))
  result <- result[order(result$label, match(result$selection, names(engagement_report_selections))), , drop = FALSE]
  result$label <- as.character(result$label)
  rownames(result) <- NULL
  result
}

# Input: an existing pilot or cohort run directory. Returns the saved tables
# used for plotting and figure text. Missing paired support stays unavailable.
context_switch_engagement_report_data <- function(run_dir) {
  run <- read_engagement_report_run(run_dir)
  captions <- c(
    cohort_overview = paste("Each point is one mouse's mean session value; mice receive equal weight.",
      "Only mice with both criterion groups are shown; panel labels report matched mice. Values are in seconds."),
    mouse_differences = paste("Each point is one mouse's criterion-met minus criterion-unmet mean.",
      "Positive values indicate longer latency on criterion-met days. Values are in seconds."),
    pilot_sessions = paste("Each point is the session median; labels show timed-choice counts and IQRs.",
      "IQR is unavailable below two timed choices. Values are in seconds.")
  )
  if (run$scope == "session") {
    session <- run$tables$session_selections
    session <- session[match(names(engagement_report_selections), session$selection), , drop = FALSE]
    session$selection_name <- unname(engagement_report_selections[session$selection])
    session$unit <- "seconds"
    session$label_y <- ifelse(is.finite(session$median_s), session$median_s, 0)
    session$point_label <- ifelse(is.finite(session$median_s),
      paste0("n=", session$n_timed, "; IQR=", ifelse(is.finite(session$iqr_s),
        formatC(session$iqr_s, format = "fg", digits = 3L), "NA")),
      paste0("n=", session$n_timed, "; median=NA; IQR=NA"))
    return(list(pilot_sessions = session, pairing_status = "unavailable: single session",
                companion_table = engagement_report_companion_table(run), unit = "seconds",
                figure_captions = captions[c("pilot_sessions")]))
  }
  overview <- engagement_report_overview(run)
  inference <- run$tables$inference
  overview$n_paired_mice <- inference$n_paired[match(overview$endpoint, inference$endpoint)]
  differences <- run$tables$mouse_differences
  differences$endpoint_name <- unname(engagement_report_endpoints[differences$endpoint])
  differences$unit <- "seconds"
  list(overview = overview, mouse_differences = differences, inference = inference,
       companion_table = engagement_report_companion_table(run), unit = "seconds",
       paired_support = run$tables$support,
       figure_captions = captions[c("cohort_overview", "mouse_differences")])
}

# Input: paired rows from support.csv and one tested endpoint. Returns a
# compact facet label reporting paired mice and label-specific session/trial
# support from those rows. Trial counts are trials.
engagement_endpoint_support_label <- function(support, endpoint, n_paired_mice) {
  rows <- support[support$scope == "paired" & support$endpoint == endpoint, , drop = FALSE]
  group_text <- vapply(c("criterion-met", "criterion-unmet"), function(label) {
    current <- rows[rows$label == label, , drop = FALSE]
    short_label <- if (label == "criterion-met") "Met" else "Unmet"
    if (endpoint == "post_omission_minus_reward") {
      omission <- current[current$measure == "n_post_omission", , drop = FALSE]
      reward <- current[current$measure == "n_post_reward", , drop = FALSE]
      sprintf("%s: omission %d sessions/%d trials; reward %d sessions/%d trials", short_label,
        if (nrow(omission)) omission$n_sessions[1L] else 0L,
        if (nrow(omission)) omission$total_count[1L] else 0L,
        if (nrow(reward)) reward$n_sessions[1L] else 0L,
        if (nrow(reward)) reward$total_count[1L] else 0L)
    } else {
      measure <- engagement_endpoint_support_measure[[endpoint]]
      current <- current[current$measure == measure, , drop = FALSE]
      sprintf("%s: %d sessions/%d trials", short_label,
        if (nrow(current)) current$n_sessions[1L] else 0L,
        if (nrow(current)) current$total_count[1L] else 0L)
    }
  }, character(1))
  paste0(unname(engagement_report_endpoints[[endpoint]]), " (n=", n_paired_mice,
         " mice)\n", paste(group_text, collapse = "\n"))
}

# Input: the seven E3 inference rows and paired support rows. Returns a
# character vector named by endpoint with endpoint, paired mice, and each
# criterion group's contributing session/trial counts.
engagement_report_facet_labels <- function(inference, support) {
  labels <- vapply(seq_len(nrow(inference)), function(i) {
    engagement_endpoint_support_label(support, inference$endpoint[i], inference$n_paired[i])
  }, character(1))
  stats::setNames(labels, inference$endpoint)
}

# Input: one completed run directory. Saves captioned light-background PNGs
# beside the E3 tables and returns named absolute paths to those figures.
plot_context_switch_engagement <- function(run_dir) {
  report <- context_switch_engagement_report_data(run_dir)
  run_dir <- normalizePath(run_dir, mustWork = TRUE)
  if ("pilot_sessions" %in% names(report)) {
    paths <- c(pilot_sessions = file.path(run_dir, "engagement_pilot_sessions.png"),
               companion_table = file.path(run_dir, "engagement_companion_table.png"))
    pilot_plot <- ggplot2::ggplot(report$pilot_sessions,
      ggplot2::aes(x = selection_name, y = median_s)) +
      ggplot2::geom_point(color = classification_group_colors[1L], size = 2.8, na.rm = TRUE) +
      ggplot2::geom_text(ggplot2::aes(y = label_y, label = point_label),
        hjust = -0.1, size = 3.1) +
      ggplot2::scale_x_discrete(limits = rev(unname(engagement_report_selections)), drop = FALSE) +
      ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0.05, 0.55))) +
      ggplot2::labs(title = "Pilot session choice latency",
                    subtitle = paste(report$pilot_sessions$session[[1L]],
                                     "Paired comparison unavailable for a single session", sep = "\n"),
                    x = NULL, y = "Median latency (seconds)",
                    caption = paste(strwrap(report$figure_captions[["pilot_sessions"]], width = 105), collapse = "\n")) +
      classification_plot_theme() + ggplot2::coord_flip(clip = "off") +
      ggplot2::theme(plot.margin = ggplot2::margin(6, 45, 6, 6))
    save_engagement_report_plot(pilot_plot, paths[["pilot_sessions"]], width = 10, height = 6.5)
    save_engagement_companion_table(report$companion_table, paths[["companion_table"]])
    return(paths)
  }

  paths <- c(cohort_overview = file.path(run_dir, "engagement_cohort_overview.png"),
             mouse_differences = file.path(run_dir, "engagement_mouse_differences.png"),
             companion_table = file.path(run_dir, "engagement_companion_table.png"))
  overview <- report$overview
  overview$label_name <- factor(overview$label, levels = c("criterion-met", "criterion-unmet"),
                                labels = c("Criterion met", "Criterion unmet"))
  facet_labels <- engagement_report_facet_labels(report$inference, report$paired_support)
  overview$endpoint_name <- factor(unname(facet_labels[overview$endpoint]),
                                   levels = unname(facet_labels[names(engagement_report_endpoints)[1:6]]))
  overview_plot <- ggplot2::ggplot(overview,
    ggplot2::aes(x = label_name, y = value_s, group = mouse, color = label)) +
    ggplot2::geom_line(color = "#777777", linewidth = 0.45, alpha = 0.8) +
    ggplot2::geom_point(size = 2.5) +
    classification_color_scale() +
    ggplot2::facet_wrap(~ endpoint_name, scales = "free_y", ncol = 2) +
    ggplot2::labs(title = "Choice latency by criterion group", x = NULL, y = "Mouse mean (seconds)",
      color = "Session group", caption = paste(strwrap(report$figure_captions[["cohort_overview"]],
        width = 105), collapse = "\n")) +
    classification_plot_theme() + ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 15, hjust = 1))
  save_engagement_report_plot(overview_plot, paths[["cohort_overview"]], width = 11, height = 10)

  differences <- report$mouse_differences[is.finite(report$mouse_differences$difference_s), , drop = FALSE]
  differences$endpoint_name <- factor(unname(facet_labels[differences$endpoint]),
                                      levels = unname(facet_labels[names(engagement_report_endpoints)]))
  difference_plot <- ggplot2::ggplot(differences,
    ggplot2::aes(x = difference_s, y = mouse)) +
    ggplot2::geom_vline(xintercept = 0, color = "#555555", linewidth = 0.5) +
    ggplot2::geom_point(color = classification_group_colors[1L], size = 2.7) +
    ggplot2::facet_wrap(~ endpoint_name, scales = "free_x", ncol = 2) +
    ggplot2::labs(title = "Paired mouse latency differences", x = "Met minus unmet (seconds)", y = "Mouse",
      caption = paste(strwrap(report$figure_captions[["mouse_differences"]], width = 105), collapse = "\n")) +
    classification_plot_theme()
  save_engagement_report_plot(difference_plot, paths[["mouse_differences"]], width = 11, height = 11)
  save_engagement_companion_table(report$companion_table, paths[["companion_table"]])
  paths
}

# Inputs: saved session selections keyed by mouse, session, selection and
# label, plus one selection ID. Returns one point per finite session median
# and one median and type-7 quartile summary per mouse and label. Latencies
# are seconds and plot_y is an offset row coordinate. Singleton groups have
# unavailable quartiles.
engagement_session_cloud_data <- function(selections, selection = "all_choices") {
  keep <- selections$selection == selection & is.finite(selections$median_s) &
    selections$label %in% choice_labels
  points <- selections[which(keep), c("mouse", "session", "label", "median_s"), drop = FALSE]
  if (!nrow(points)) stop("No session medians are available for ", selection, ".", call. = FALSE)
  mice <- sort(unique(points$mouse))
  points$plot_y <- match(points$mouse, mice) + ifelse(points$label == "criterion-met", 0.18, -0.18)

  grouped_rows <- split(seq_len(nrow(points)), list(points$mouse, points$label), drop = TRUE)
  groups <- do.call(rbind, lapply(grouped_rows, function(rows) {
    values <- points$median_s[rows]
    quartiles <- if (length(values) >= 2L) {
      stats::quantile(values, c(0.25, 0.75), type = 7L, names = FALSE)
    } else c(NA_real_, NA_real_)
    data.frame(points[rows[1L], c("mouse", "label", "plot_y")], median_s = stats::median(values),
               q1_s = quartiles[1L], q3_s = quartiles[2L])
  }))
  list(points = points, groups = groups, mice = mice)
}

# Input: one completed engagement run directory. Writes the all-choice session
# median latency PNG in seconds and returns its absolute path.
plot_context_switch_engagement_session_cloud <- function(run_dir) {
  run <- read_engagement_report_run(run_dir)
  path <- file.path(run$run_dir, "engagement_session_latency_cloud.png")
  render_engagement_session_cloud(run$tables$session_selections, "all_choices", path)
}

# Input: one completed engagement run directory. Writes session median
# latency PNGs for the eight additional selections and returns absolute paths
# named by selection ID. All plots use seconds.
plot_context_switch_engagement_session_clouds <- function(run_dir) {
  run <- read_engagement_report_run(run_dir)
  selections <- setdiff(names(engagement_report_selections), "all_choices")
  filenames <- paste0("engagement_session_latency_cloud_", selections, ".png")
  paths <- stats::setNames(file.path(run$run_dir, filenames), selections)
  for (selection in selections) {
    paths[[selection]] <- render_engagement_session_cloud(
      run$tables$session_selections, selection, paths[[selection]]
    )
  }
  paths
}

# Inputs: loaded session selection data, one listed selection ID, and output
# PNG path. Plots session medians and their group quartiles in seconds.
# Returns the absolute path to the PNG.
render_engagement_session_cloud <- function(selections, selection, path) {
  data <- engagement_session_cloud_data(selections, selection)
  positive <- all(data$points$median_s > 0)
  x_scale <- if (positive) ggplot2::scale_x_log10() else ggplot2::scale_x_continuous()
  x_label <- if (positive) "Session median latency (seconds, log scale)" else "Session median latency (seconds)"
  colors <- stats::setNames(classification_group_colors[1:2], choice_labels)
  title <- "Session choice latency by mouse"
  if (selection != "all_choices") {
    title <- paste0(title, " (", tolower(engagement_report_selections[[selection]]), ")")
  }

  plot <- ggplot2::ggplot(data$points, ggplot2::aes(x = median_s, y = plot_y, color = label)) +
    ggplot2::geom_hline(yintercept = seq(0.5, length(data$mice) + 0.5, by = 1),
                        color = "#e3e3e3", linewidth = 0.3) +
    ggplot2::geom_point(position = ggplot2::position_jitter(width = 0, height = 0.09, seed = 0L),
                         size = 1.4, alpha = 0.55) +
    ggplot2::geom_linerange(data = data$groups, ggplot2::aes(xmin = q1_s, xmax = q3_s),
                            linewidth = 0.9, na.rm = TRUE, show.legend = FALSE) +
    ggplot2::geom_point(data = data$groups, shape = 21, fill = "white", size = 3,
                         stroke = 0.9, show.legend = FALSE) +
    ggplot2::scale_y_continuous(breaks = seq_along(data$mice), labels = data$mice) +
    x_scale +
    ggplot2::scale_color_manual(values = colors, breaks = choice_labels,
                                labels = c("Criterion met", "Criterion unmet")) +
    ggplot2::guides(color = ggplot2::guide_legend(override.aes = list(size = 2.7, alpha = 1))) +
    ggplot2::labs(title = title,
                   subtitle = sprintf("%d sessions across %d mice", nrow(data$points), length(data$mice)),
                   x = x_label, y = NULL, color = NULL,
                   caption = paste("Each small dot is one session. Open circles show the median across sessions.",
                                   "Bars span the 25th to 75th percentiles within each mouse and criterion group.",
                                   sep = "\n")) +
    classification_plot_theme() +
    ggplot2::theme(panel.grid.major.y = ggplot2::element_blank())
  save_engagement_report_plot(plot, path, width = 10, height = 7)
}

# Input: ggplot object and path with physical dimensions in inches. Writes a
# 220 dpi PNG with a white background and returns the normalized output path.
save_engagement_report_plot <- function(plot, path, width, height) {
  ggplot2::ggsave(filename = path, plot = plot, width = width, height = height,
                  units = "in", dpi = 220, bg = "white")
  normalizePath(path, mustWork = TRUE)
}

# Input: companion table with label, selection and support/count columns.
# Writes a white-background PNG table and returns its normalized path.
save_engagement_companion_table <- function(table, path) {
  display <- table
  display$trial_count <- ifelse(is.finite(display$median_count),
    sprintf("%g [%g-%g]", display$median_count, display$min_count, display$max_count), "NA")
  display$manual_count <- sprintf("%d/%d", display$n_manual_reward, display$manual_reward_denominator)
  columns <- c("label", "selection_name", "n_sessions", "trial_count", "n_uncoded", "n_no_choice",
               "n_incomplete", "n_post_omission", "n_post_reward", "manual_count")
  headers <- c("Group", "Selection", "Sessions", "Timed trials\nmedian [min-max]", "Uncoded",
               "No choice", "Incomplete", "Post omission", "Post reward", "Manual reward\nnumerator/denominator")
  values <- as.matrix(display[columns])
  values[is.na(values)] <- "NA"
  row_count <- nrow(values)
  column_x <- seq(0.03, 0.87, length.out = length(columns))
  row_y <- seq(0.90, 0.06, length.out = row_count + 1L)
  path <- normalizePath(path, mustWork = FALSE)
  grDevices::png(path, width = 3600, height = max(850, 90 * (row_count + 2L)), res = 220, bg = "white")
  on.exit(grDevices::dev.off(), add = TRUE)
  grid::grid.newpage()
  grid::grid.text("Trial availability and exclusions by criterion group", x = 0.5, y = 0.97,
                  gp = grid::gpar(fontface = "bold", fontsize = 15))
  for (j in seq_along(columns)) {
    grid::grid.text(headers[j], x = column_x[j], y = row_y[1L], just = "center",
                    gp = grid::gpar(fontface = "bold", fontsize = 8.2))
  }
  if (row_count) for (i in seq_len(row_count)) {
    color <- if (display$label[i] == "criterion-met") classification_group_colors[1L] else
      if (display$label[i] == "criterion-unmet") classification_group_colors[2L] else classification_group_colors[3L]
    for (j in seq_along(columns)) {
      grid::grid.text(as.character(values[i, j]), x = column_x[j], y = row_y[i + 1L], just = "center",
                      gp = grid::gpar(col = if (j == 1L) color else "black", fontsize = 7.7))
    }
  }
  grid::grid.text("Exclusions and manual rewards are group totals. Post-omission and post-reward counts support the contrast.",
                  x = 0.02, y = 0.025, just = "left", gp = grid::gpar(fontsize = 8))
  normalizePath(path, mustWork = TRUE)
}

if (sys.nframe() == 0L) {
  arguments <- commandArgs(TRUE)
  cloud_options <- c("--session-cloud", "--session-clouds")
  if (!length(arguments) %in% c(2L, 3L) || !identical(arguments[[1L]], "--run-dir") ||
      (length(arguments) == 3L && !arguments[[3L]] %in% cloud_options)) {
    stop("Usage: Rscript --vanilla src/Rcode/plot_context_switch_engagement.R ",
         "--run-dir <completed-run> [--session-cloud | --session-clouds]",
         call. = FALSE)
  }
  result <- if (length(arguments) == 2L) {
    plot_context_switch_engagement(arguments[[2L]])
  } else if (identical(arguments[[3L]], "--session-cloud")) {
    plot_context_switch_engagement_session_cloud(arguments[[2L]])
  } else plot_context_switch_engagement_session_clouds(arguments[[2L]])
  print(result)
}
