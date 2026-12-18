# Build the paired cohort latency figure from saved engagement tables.
for (.engagement_overview_frame in rev(sys.frames())) {
  if (!is.null(.engagement_overview_frame$ofile)) {
    .engagement_overview_dir <- dirname(normalizePath(.engagement_overview_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.engagement_overview_dir, "plot_tts_session_classification.R"), local = TRUE)
rm(.engagement_overview_frame, .engagement_overview_dir)

engagement_report_endpoints <- c(
  overall_median = "All choices: median",
  overall_iqr = "All choices: IQR",
  first_correct = "First correct choice",
  after_reward = "After reward",
  after_omission = "After omission",
  after_incorrect = "After incorrect choice",
  post_omission_minus_reward = "Omission minus reward"
)

engagement_endpoint_support_measure <- c(
  overall_median = "all_choices", overall_iqr = "all_choices", first_correct = "first_correct",
  after_reward = "after_reward", after_omission = "after_omission", after_incorrect = "after_incorrect"
)

# Inputs: saved mouse_differences (one row per mouse and endpoint), inference
# (one row per endpoint) and support (one row per paired endpoint, group and
# measure) data frames. Returns a six-facet ggplot with the paired group means
# in seconds, saved inference in ms, and dimensionless d_z and p-values.
plot_engagement_overview <- function(differences, inference, support) {
  endpoints <- names(engagement_endpoint_support_measure)
  overview <- engagement_overview_points(differences)
  overview$label_name <- factor(overview$label, levels = c("criterion-met", "criterion-unmet"),
                                labels = c("Criterion met", "Criterion unmet"))
  overview$endpoint <- factor(overview$endpoint, levels = endpoints)
  means <- engagement_overview_group_means(overview)
  intervals <- means[is.finite(means$lower_s) & is.finite(means$upper_s), , drop = FALSE]
  stats_rows <- inference[match(endpoints, inference$endpoint), , drop = FALSE]
  stats_rows$endpoint <- endpoints
  support_labels <- engagement_report_facet_labels(stats_rows, support)
  stats_labels <- engagement_overview_inference_text(stats_rows, sep = "\n")
  facet_labels <- stats::setNames(paste(support_labels, stats_labels, sep = "\n"), endpoints)
  caption <- engagement_overview_caption(inference)

  ggplot2::ggplot(overview, ggplot2::aes(x = label_name, y = value_s, group = mouse, color = label)) +
    ggplot2::geom_line(color = "#777777", linewidth = 0.45, alpha = 0.8) +
    ggplot2::geom_point(size = 2.5) +
    ggplot2::geom_errorbar(data = intervals, ggplot2::aes(x = label_name, ymin = lower_s, ymax = upper_s),
      inherit.aes = FALSE, position = ggplot2::position_nudge(x = .15), width = .10,
      linewidth = .7, color = "#292E34") +
    ggplot2::geom_point(data = means, ggplot2::aes(x = label_name, y = mean_s),
      inherit.aes = FALSE, position = ggplot2::position_nudge(x = .15), shape = 95,
      size = 6, color = "#292E34") +
    ggplot2::scale_x_discrete(drop = FALSE) +
    classification_color_scale() +
    ggplot2::guides(color = "none") +
    ggplot2::facet_wrap(~ endpoint, scales = "free_y", ncol = 2L, drop = FALSE,
      labeller = ggplot2::as_labeller(facet_labels)) +
    ggplot2::labs(title = "Choice latency by criterion group", x = NULL, y = "Mouse mean (seconds)",
      caption = paste(strwrap(caption, width = 112), collapse = "\n")) +
    classification_plot_theme()
}

# Input: one finite mouse value in seconds per paired mouse, endpoint and
# criterion group. Returns group means and pointwise 95% t limits in seconds.
# A group with one mouse supplies its mean and missing interval bounds.
engagement_overview_group_means <- function(overview) {
  means <- overview[FALSE, c("endpoint", "label_name")]
  means$mean_s <- means$lower_s <- means$upper_s <- numeric()
  groups <- split(overview, overview[c("endpoint", "label_name")], drop = TRUE)
  for (group in groups) {
    n <- nrow(group)
    value <- mean(group$value_s)
    margin <- if (n >= 2L) stats::qt(.975, n - 1L) * stats::sd(group$value_s) / sqrt(n) else NA_real_
    means <- rbind(means, data.frame(group[1L, c("endpoint", "label_name")],
      mean_s = value, lower_s = value - margin, upper_s = value + margin))
  }
  means
}

# Input: saved mouse_differences data frame keyed by mouse and endpoint.
# Returns two group means in seconds per mouse and overview endpoint with
# both groups available, plus the contributing session count per group.
engagement_overview_points <- function(differences) {
  endpoints <- names(engagement_endpoint_support_measure)
  paired <- differences[differences$endpoint %in% endpoints & is.finite(differences$difference_s), , drop = FALSE]
  data.frame(
    mouse = rep(paired$mouse, 2L),
    endpoint = rep(paired$endpoint, 2L),
    label = rep(c("criterion-met", "criterion-unmet"), each = nrow(paired)),
    value_s = c(paired$mean_met_s, paired$mean_unmet_s),
    n_sessions = c(paired$n_met, paired$n_unmet),
    stringsAsFactors = FALSE
  )
}

# Inputs: paired support data frame, a character endpoint ID and a numeric
# mouse count. Returns one descriptive facet label with counts by group.
engagement_endpoint_support_label <- function(support, endpoint, n_paired_mice) {
  rows <- support[which(support$scope == "paired" & support$endpoint == endpoint), , drop = FALSE]
  group_text <- vapply(c("criterion-met", "criterion-unmet"), function(label) {
    current <- rows[which(rows$label == label), , drop = FALSE]
    short_label <- if (label == "criterion-met") "Met" else "Unmet"
    if (endpoint == "post_omission_minus_reward") {
      return(paste0(short_label, ": omission ", engagement_support_counts(current, "n_post_omission"),
                    "; reward ", engagement_support_counts(current, "n_post_reward")))
    }
    paste0(short_label, ": ", engagement_support_counts(current, engagement_endpoint_support_measure[[endpoint]]))
  }, character(1))
  mouse_text <- if (is.finite(n_paired_mice)) {
    sprintf("n=%d %s", n_paired_mice, if (n_paired_mice == 1L) "mouse" else "mice")
  } else "paired mice unavailable"
  paste0(engagement_report_endpoints[[endpoint]], " (", mouse_text, ")\n", paste(group_text, collapse = "\n"))
}

# Inputs: support data frame for one endpoint and group, and a character
# measure ID. Returns one displayed session/trial count or "unavailable".
engagement_support_counts <- function(rows, measure) {
  row <- rows[match(measure, rows$measure), , drop = FALSE]
  if (!is.finite(row$n_sessions) || !is.finite(row$total_count)) return("unavailable")
  sprintf("%d sessions/%d trials", row$n_sessions, row$total_count)
}

# Inputs: saved inference rows keyed by endpoint and the saved support data
# frame. Returns a character vector of descriptive labels named by endpoint.
engagement_report_facet_labels <- function(inference, support) {
  labels <- vapply(seq_len(nrow(inference)), function(i) {
    engagement_endpoint_support_label(support, inference$endpoint[i], inference$n_paired[i])
  }, character(1))
  stats::setNames(labels, inference$endpoint)
}

# Inputs: saved inference data frame with effects and intervals in seconds,
# plus unitless d_z and Holm p; sep is the character line separator. Returns
# one label per row with signed means and intervals rounded to whole ms.
engagement_overview_inference_text <- function(inference, sep = ". ") {
  mean <- ifelse(is.finite(inference$mean_difference_s),
    sprintf("%+.0f ms", 1000 * inference$mean_difference_s), "unavailable")
  interval <- ifelse(is.finite(inference$ci_lower_s) & is.finite(inference$ci_upper_s),
    sprintf("[%+.0f, %+.0f] ms", 1000 * inference$ci_lower_s, 1000 * inference$ci_upper_s), "unavailable")
  effect <- ifelse(is.finite(inference$d_z), sprintf("%+.2f", inference$d_z), "unavailable")
  p <- ifelse(is.finite(inference$p_t_holm), sprintf("%.4g", inference$p_t_holm), "unavailable")
  labels <- paste(paste0("Mean ", mean, ", 95% CI ", interval),
                  paste0("Paired Cohen's d_z = ", effect, ", paired t Holm p = ", p), sep = sep)
  reason <- inference$unavailable_reason
  if (!is.null(reason)) {
    unavailable <- which(!is.finite(inference$mean_difference_s) & !is.na(reason) & nzchar(reason))
    labels[unavailable] <- paste(labels[unavailable], reason[unavailable], sep = sep)
  }
  labels
}

# Input: saved inference data frame keyed by endpoint. Returns a character
# caption documenting the paired plot, planned Holm families and seventh test.
engagement_overview_caption <- function(inference) {
  seventh <- inference[match("post_omission_minus_reward", inference$endpoint), , drop = FALSE]
  paste(
    "Each line connects one mouse's mean session values in seconds.",
    "Dark ticks and bars show the group means and their pointwise 95% t intervals across paired mice.",
    "Labels give met-minus-unmet differences and pointwise 95% t intervals.",
    "Overall median is the single primary endpoint (raw p = Holm p).",
    "Holm correction for the paired t test spans the six secondary endpoints, including the within-session subtraction.",
    paste0("Omission-minus-reward contrast. ", engagement_overview_inference_text(seventh), ".")
  )
}
