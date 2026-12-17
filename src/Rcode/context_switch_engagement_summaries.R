# Equal-session estimates and paired-mouse inference for engagement latencies.
.engagement_summary_file <- NULL
.engagement_summary_frame <- NULL
for (.engagement_summary_frame in rev(sys.frames())) {
  if (!is.null(.engagement_summary_frame$ofile)) {
    .engagement_summary_file <- .engagement_summary_frame$ofile
    break
  }
}
if (is.null(.engagement_summary_file)) {
  .engagement_summary_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.engagement_summary_file)) {
    .engagement_summary_file <- gsub("~+~", " ", .engagement_summary_file, fixed = TRUE)
  }
}
source(file.path(dirname(normalizePath(.engagement_summary_file, mustWork = TRUE)),
                 "context_switch_choice_summaries.R"), local = TRUE)
rm(.engagement_summary_file, .engagement_summary_frame)

# Args: list of summarize_engagement_session() results (one per measured
# mouse/session) and verified labels with character mouse, session and label
# columns. Latencies and their differences are in seconds; counts are unitless.
# Returns five data.frames: labeled session_selections and session_counts,
# mouse_differences (one row per mouse and endpoint), inference (one row per
# endpoint), and support (descriptive and endpoint-specific group counts).
summarize_engagement_cohort <- function(session_results, labels) {
  keys <- c("mouse", "session")
  if (length(session_results)) {
    counts <- do.call(rbind, lapply(session_results, `[[`, "session_counts"))
    selections <- do.call(rbind, lapply(session_results, `[[`, "session_selections"))
  } else {
    empty <- empty_engagement_session_tables()
    counts <- empty$session_counts
    selections <- empty$session_selections
  }
  if (anyNA(counts[keys]) || anyDuplicated(counts[keys])) {
    stop("Expected one engagement counts row per scoped session.", call. = FALSE)
  }
  counts <- merge(counts, labels[c(keys, "label")], by = keys, all.x = TRUE, sort = FALSE)
  if (anyDuplicated(counts[keys]) || any(!counts$label %in% c(choice_labels, "unavailable"))) {
    stop("Expected one verified criterion label per scoped engagement session.", call. = FALSE)
  }
  selections <- merge(selections, counts[c(keys, "label")], by = keys, all.x = TRUE, sort = FALSE)
  if (anyNA(selections$label) || anyDuplicated(selections[c(keys, "selection")])) {
    stop("Invalid session keys in engagement selections.", call. = FALSE)
  }

  endpoint_selections <- c(overall_median = "all_choices", overall_iqr = "all_choices",
                           first_correct = "first_correct", after_reward = "after_reward",
                           after_omission = "after_omission", after_incorrect = "after_incorrect")
  endpoints <- lapply(names(endpoint_selections), function(endpoint) {
    selection <- endpoint_selections[[endpoint]]
    rows <- selections[selections$selection == selection, ]
    value <- if (endpoint == "overall_iqr") rows$iqr_s else rows$median_s
    data.frame(rows[c(keys, "label", "n_timed")], value_s = value)
  })
  names(endpoints) <- names(endpoint_selections)
  endpoints$post_omission_minus_reward <- data.frame(
    counts[c(keys, "label", "n_post_omission", "n_post_reward")], value_s = counts$post_omission_minus_reward_s
  )
  endpoint_values <- do.call(rbind, lapply(names(endpoints), function(endpoint) {
    rows <- endpoints[[endpoint]]
    data.frame(rows[c(keys, "label", "value_s")], endpoint = rep(endpoint, nrow(rows)))
  }))
  mouse_differences <- engagement_mouse_differences(endpoint_values)
  inference <- engagement_cohort_inference(mouse_differences, names(endpoints))
  support <- engagement_cohort_support(selections, counts, endpoints, endpoint_selections, mouse_differences)
  list(session_selections = selections, session_counts = counts, mouse_differences = mouse_differences,
       inference = inference, support = support)
}

# Args: one keyed row per mouse/session/endpoint with group label and value_s
# in seconds. Returns each mouse's group means and met-minus-unmet difference
# in seconds, and counts of contributing sessions per group.
engagement_mouse_differences <- function(values) {
  keys <- c("mouse", "endpoint")
  values <- values[values$label %in% choice_labels, ]
  if (!nrow(values)) return(data.frame(mouse = character(), endpoint = character(), mean_met_s = numeric(),
    mean_unmet_s = numeric(), n_met = integer(), n_unmet = integer(), difference_s = numeric()))
  moments <- choice_group_moments(values, c(keys, "label"), values$value_s)
  met <- moments[moments$label == "criterion-met", c(keys, "mean", "n"), drop = FALSE]
  unmet <- moments[moments$label == "criterion-unmet", c(keys, "mean", "n"), drop = FALSE]
  paired <- merge(met, unmet, by = keys, all = TRUE, sort = FALSE, suffixes = c("_met", "_unmet"))
  data.frame(paired[keys], mean_met_s = paired$mean_met, mean_unmet_s = paired$mean_unmet,
             n_met = ifelse(is.na(paired$n_met), 0L, paired$n_met),
             n_unmet = ifelse(is.na(paired$n_unmet), 0L, paired$n_unmet),
             difference_s = paired$mean_met - paired$mean_unmet)
}

# Args: mouse differences in seconds and the ordered character endpoint IDs.
# Returns seven rows of paired effects and pointwise CI limits in seconds,
# unitless d_z and counts, and adjusted p-values within each planned family.
engagement_cohort_inference <- function(mouse_differences, endpoint_ids) {
  rows <- lapply(endpoint_ids, function(endpoint) {
    differences <- mouse_differences$difference_s[mouse_differences$endpoint == endpoint]
    fitted <- summarize_paired_inference(differences[is.finite(differences)], zero_tolerance = 0)
    seconds <- c("mean_difference", "median_difference", "sd_difference", "ci_lower", "ci_upper")
    names(fitted)[match(seconds, names(fitted))] <- paste0(seconds, "_s")
    fitted$p_sign_raw <- fitted$n_effective <- NULL
    family <- if (endpoint == "overall_median") "primary" else "secondary"
    data.frame(endpoint = endpoint, family = family, fitted)
  })
  inference <- do.call(rbind, rows)
  for (method in c("t", "wilcoxon")) {
    for (adjustment in c("holm", "bonferroni")) {
      raw <- inference[[paste0("p_", method, "_raw")]]
      adjusted <- rep(NA_real_, nrow(inference))
      primary <- inference$family == "primary"
      adjusted[primary] <- stats::p.adjust(raw[primary], method = adjustment, n = 1L)
      adjusted[!primary] <- stats::p.adjust(raw[!primary], method = adjustment, n = 6L)
      inference[[paste0("p_", method, "_", adjustment)]] <- adjusted
    }
  }
  inference
}

# Args: labeled session tables; endpoint tables keyed by session and label
# with value_s (seconds) and associated trial counts; endpoint selection map;
# and one row per mouse/endpoint difference in seconds. Returns unitless
# contributor counts and trial-count distributions by scope and label.
engagement_cohort_support <- function(selections, counts, endpoints, endpoint_selections, mouse_differences) {
  count_fields <- c("n_post_omission", "n_post_reward", "n_manual_reward", "manual_reward_denominator")
  selection_ids <- unique(selections$selection)
  by_label <- lapply(choice_labels, function(label) {
    labeled_selections <- selections[selections$label == label, ]
    labeled_counts <- counts[counts$label == label, ]
    descriptive_selections <- lapply(selection_ids, function(selection) {
      rows <- labeled_selections[labeled_selections$selection == selection, ]
      engagement_support_row("descriptive", label, NA_character_, selection, rows$mouse, rows$n_timed)
    })
    descriptive_counts <- lapply(count_fields, function(field) {
      engagement_support_row("descriptive", label, NA_character_, field, labeled_counts$mouse, labeled_counts[[field]])
    })
    paired <- lapply(names(endpoints), function(endpoint) {
      mice <- mouse_differences$mouse[mouse_differences$endpoint == endpoint & is.finite(mouse_differences$difference_s)]
      rows <- endpoints[[endpoint]]
      rows <- rows[rows$label == label & rows$mouse %in% mice & is.finite(rows$value_s), ]
      if (endpoint == "post_omission_minus_reward") {
        return(rbind(
          engagement_support_row("paired", label, endpoint, "n_post_omission", rows$mouse, rows$n_post_omission),
          engagement_support_row("paired", label, endpoint, "n_post_reward", rows$mouse, rows$n_post_reward)
        ))
      }
      engagement_support_row("paired", label, endpoint, endpoint_selections[[endpoint]], rows$mouse, rows$n_timed)
    })
    do.call(rbind, c(descriptive_selections, descriptive_counts, paired))
  })
  do.call(rbind, by_label)
}

# Args: scope, label, endpoint and measure (character scalar keys), plus a
# vector of mouse IDs and one unitless count per eligible session. Returns one
# support row with unique mouse and session counts and the count distribution.
engagement_support_row <- function(scope, label, endpoint, measure, mice, counts) {
  data.frame(scope = scope, label = label, endpoint = endpoint, measure = measure,
             n_mice = length(unique(mice)), n_sessions = length(counts), total_count = sum(counts),
             median_count = stats::median(counts), min_count = if (length(counts)) min(counts) else NA_real_,
             max_count = if (length(counts)) max(counts) else NA_real_)
}
