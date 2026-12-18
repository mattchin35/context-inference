# Build the new supporting figures and choice-4 table from saved report inputs.

for (.support_source_frame in rev(sys.frames())) {
  if (!is.null(.support_source_frame$ofile)) {
    .support_source_dir <- dirname(normalizePath(.support_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.support_source_dir, "plot_tts_session_classification.R"), local = TRUE)
rm(.support_source_frame, .support_source_dir)

report_support_outcomes <- c(switch_persistence = "Previous-side choice after switch",
                             post_first_correct_accuracy = "Accuracy after first correct choice")

# Args: reference is reference_inference.csv keyed by outcome and contrast,
# and split is split_inference.csv with additional design and portion keys.
# Mean and pointwise 95% interval columns (mean_pp, ci_lower_pp, ci_upper_pp)
# are in percentage points. Returns a ggplot of the two four-choice averages
# with their saved intervals and each whole-session reference shown once.
plot_report_split_averages <- function(reference, split) {
  outcomes <- names(report_support_outcomes)
  fields <- c("outcome", "mean_pp", "ci_lower_pp", "ci_upper_pp")
  comparisons <- c("whole_session whole" = "Whole session", "five_fold shared" = "Five-fold shared",
    "five_fold heldout" = "Five-fold held-out", "ten_fold shared" = "Ten-fold shared",
    "ten_fold heldout" = "Ten-fold held-out", "chronological shared" = "Chronological shared",
    "chronological heldout" = "Chronological held-out")
  split_key <- paste(split$design, split$portion)
  keep <- split$contrast == "average" & split$outcome %in% outcomes & split_key %in% names(comparisons)[-1L]
  reference_rows <- reference[reference$contrast == "average" & reference$outcome %in% outcomes, fields]
  reference_rows$comparison <- comparisons[[1L]]
  reference_rows$portion <- "whole"
  split_rows <- split[keep, c(fields, "portion")]
  split_rows$comparison <- unname(comparisons[split_key[keep]])
  estimates <- rbind(reference_rows, split_rows)
  estimates$comparison <- factor(estimates$comparison, levels = rev(unname(comparisons)))
  estimates$outcome <- factor(estimates$outcome, levels = outcomes, labels = unname(report_support_outcomes))
  colours <- c(whole = "#4F5862", shared = classification_group_colors[1L], heldout = classification_group_colors[2L])

  ggplot2::ggplot(estimates, ggplot2::aes(x = mean_pp, y = comparison, colour = portion)) +
    ggplot2::geom_vline(xintercept = 0, colour = "#818991", linetype = "dashed") +
    ggplot2::geom_pointrange(ggplot2::aes(xmin = ci_lower_pp, xmax = ci_upper_pp), orientation = "y") +
    ggplot2::facet_wrap(~outcome) +
    ggplot2::scale_colour_manual(values = colours, guide = "none") +
    ggplot2::labs(x = "Criterion-met minus criterion-unmet (percentage points)", y = NULL) +
    classification_plot_theme()
}

# Args: influence is influence_omissions.csv keyed by comparison, outcome,
# contrast and omitted_mouse. Its n_paired counts mice before omission, and
# full_mean and omitted_mean are in percentage points. omissions is omissions.csv
# keyed by comparison, outcome and contrast, with omitted_mean_pp in percentage
# points and n_paired_omitted after the four-session omission. Returns a ggplot
# of full references and both kinds of omission, with common effect units.
plot_report_omissions <- function(influence, omissions = NULL) {
  comparisons <- c(whole_session = "Whole session", five_fold_heldout = "Five-fold held-out")
  outcomes <- names(report_support_outcomes)
  keys <- c("comparison", "outcome")
  influence <- influence[influence$contrast == "average" &
    influence$comparison %in% names(comparisons) & influence$outcome %in% outcomes, ]
  if (!is.null(omissions)) omissions <- omissions[omissions$contrast == "average" &
    omissions$comparison %in% names(comparisons) & omissions$outcome %in% outcomes, ]

  full <- unique(influence[c(keys, "full_mean", "n_paired")])
  names(full)[names(full) == "full_mean"] <- "estimate_pp"
  full$omitted_mouse <- rep(NA_character_, nrow(full))
  full$group <- rep("Full reference", nrow(full))
  mouse <- influence[c(keys, "omitted_mouse", "omitted_mean", "n_paired")]
  names(mouse)[names(mouse) == "omitted_mean"] <- "estimate_pp"
  mouse$n_paired <- mouse$n_paired - 1L
  mouse$group <- rep("Mouse omitted", nrow(mouse))
  estimates <- rbind(full, mouse)
  rows <- c("Full reference", sort(unique(mouse$omitted_mouse)))
  if (!is.null(omissions) && nrow(omissions)) {
    early <- omissions[c(keys, "omitted_mean_pp", "n_paired_omitted")]
    names(early)[names(early) %in% c("omitted_mean_pp", "n_paired_omitted")] <- c("estimate_pp", "n_paired")
    early$omitted_mouse <- NA_character_
    early$group <- "Four early sessions"
    estimates <- rbind(estimates, early)
    rows <- c(rows, "Four early sessions")
  }
  estimates$row <- factor(ifelse(is.na(estimates$omitted_mouse), estimates$group, estimates$omitted_mouse),
                          levels = rev(rows))
  estimates$comparison <- factor(estimates$comparison, levels = names(comparisons))
  estimates$outcome <- factor(estimates$outcome, levels = outcomes)
  annotated <- estimates[estimates$group != "Mouse omitted", ]
  colours <- c("Full reference" = "#4F5862", "Mouse omitted" = classification_group_colors[1L],
               "Four early sessions" = classification_group_colors[2L])
  retained <- paste(sort(unique(mouse$n_paired)), collapse = ", ")

  ggplot2::ggplot(estimates, ggplot2::aes(x = estimate_pp, y = row)) +
    ggplot2::geom_vline(xintercept = 0, colour = "#818991", linetype = "dashed") +
    ggplot2::geom_point(ggplot2::aes(colour = group, shape = group), size = 2.6) +
    ggplot2::geom_text(data = annotated, ggplot2::aes(label = paste("n =", n_paired)), vjust = -1, size = 3.1) +
    ggplot2::facet_grid(comparison ~ outcome, labeller = ggplot2::labeller(
      comparison = comparisons, outcome = report_support_outcomes)) +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(add = 1.2)) +
    ggplot2::scale_y_discrete(expand = ggplot2::expansion(add = c(.55, .8))) +
    ggplot2::scale_colour_manual(values = colours, guide = "none") +
    ggplot2::scale_shape_manual(values = c("Full reference" = 18, "Mouse omitted" = 16,
                                          "Four early sessions" = 17), guide = "none") +
    ggplot2::labs(x = "Criterion-met minus criterion-unmet (percentage points)", y = NULL,
                  caption = sprintf("Each leave-one-mouse point shows the estimate from %s paired mice.", retained)) +
    classification_plot_theme()
}

# Args: support is robustness support.csv keyed by design, portion, mouse,
# label, outcome, stratum, position and measure. blocks and n_sessions are
# saved counts (n_sessions counts distinct sessions within the label).
# Returns one data frame row per design, portion, mouse, label and outcome
# for combined choice 4, with the unchanged block and distinct-session counts.
report_choice4_support <- function(support) {
  selected_pairs <- c("whole_session whole", "five_fold heldout")
  keep <- paste(support$design, support$portion) %in% selected_pairs & support$position == 4L &
    support$stratum == "combined" & support$measure == "choice_probability" &
    support$outcome %in% names(report_support_outcomes)
  support[which(keep), c("design", "portion", "mouse", "label", "outcome", "blocks", "n_sessions")]
}
