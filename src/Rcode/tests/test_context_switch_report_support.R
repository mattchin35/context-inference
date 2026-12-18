# Check supporting plots and the choice-4 table using synthetic saved tables.

# Inputs: a ggplot, its ggplot_build() result and names of geom classes.
# Returns the matching built data frames in plotted axis units.
support_report_layers <- function(plot, built, geoms) {
  selected <- vapply(plot$layers, function(layer) inherits(layer$geom, geoms), logical(1))
  built$data[selected]
}

# Inputs: two numeric vectors in the same units. Returns invisibly on equality.
expect_support_values <- function(observed, expected) {
  stopifnot(isTRUE(all.equal(as.numeric(observed), as.numeric(expected), tolerance = 1e-10)))
}

# Input: support module environment. Checks the seven comparisons for each
# outcome, including pointwise confidence intervals in percentage points.
# Returns invisibly.
test_report_split_averages <- function(module) {
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  reference <- data.frame(outcome = outcomes, contrast = "average", mean_pp = c(-14.1, 5.2),
    ci_lower_pp = c(-17.5, 1.1), ci_upper_pp = c(-10.9, 10.4), n_paired = 9L)
  split <- expand.grid(portion = c("shared", "heldout"), design = c("five_fold", "ten_fold", "chronological"),
    outcome = outcomes, stringsAsFactors = FALSE)
  split$contrast <- "average"
  split$mean_pp <- c(-15, -12.6, -13, -11.9, -15.6, -10.7, 5.6, 3.8, 4.7, 3.3, 5.4, 2.7)
  split$ci_lower_pp <- split$mean_pp - seq(2.5, 8, length.out = nrow(split))
  split$ci_upper_pp <- split$mean_pp + seq(4, 2, length.out = nrow(split))
  split$n_paired <- 9L
  plot <- module$plot_report_split_averages(
    rbind(transform(reference[1L, ], contrast = "choice_1", mean_pp = 80), reference),
    rbind(split[rev(seq_len(nrow(split))), ],
      transform(split[1L, ], contrast = "choice_4", mean_pp = 81),
      transform(split[2L, ], design = "whole_session", portion = "whole", mean_pp = 82))
  )
  stopifnot(inherits(plot, "ggplot"))
  built <- ggplot2::ggplot_build(plot)
  stopifnot(nrow(built$layout$layout) == 2L)
  layers <- support_report_layers(plot, built, c("GeomPoint", "GeomPointrange"))
  points <- do.call(rbind, lapply(layers, `[`, c("PANEL", "x", "y")))
  means <- sort(c(reference$mean_pp, split$mean_pp))
  effect_axis <- if (isTRUE(all.equal(as.numeric(sort(points$x)), means))) "x" else "y"
  comparison_axis <- if (effect_axis == "x") "y" else "x"
  expect_support_values(sort(points[[effect_axis]]), means)

  ends <- paste0(effect_axis, c("min", "max"))
  interval_fields <- c("PANEL", comparison_axis, ends)
  intervals <- built$data[vapply(built$data, function(layer) all(interval_fields %in% names(layer)), logical(1))]
  intervals <- do.call(rbind, lapply(intervals, `[`, interval_fields))
  plotted <- merge(points, intervals, by = c("PANEL", comparison_axis))
  stopifnot(nrow(points) == 14L, nrow(intervals) == 14L, nrow(plotted) == 14L,
            grepl("percentage points", ggplot2::get_labs(plot)[[effect_axis]], ignore.case = TRUE))
  for (outcome in outcomes) {
    original <- reference[reference$outcome == outcome, ]
    estimated <- split[split$outcome == outcome, ]
    expected <- rbind(original, estimated[names(original)])
    panel <- plotted$PANEL[match(original$mean_pp, plotted[[effect_axis]])]
    observed <- plotted[plotted$PANEL == panel, ]
    observed <- observed[order(observed[[comparison_axis]]), ]
    if (tail(observed[[effect_axis]], 1L) == original$mean_pp) observed <- observed[7:1, ]
    stopifnot(length(unique(observed[[comparison_axis]])) == 7L)
    expect_support_values(observed[[effect_axis]], expected$mean_pp)
    expect_support_values(observed[[ends[1L]]], expected$ci_lower_pp)
    expect_support_values(observed[[ends[2L]]], expected$ci_upper_pp)
  }
}

# Input: support module environment. Checks one full reference, nine leave-one
# estimates and one four-session omission per facet, with paired denominators.
# Returns invisibly.
test_report_omissions <- function(module) {
  mice <- sprintf("CT%03d", 1:9)
  comparisons <- c("whole_session", "five_fold_heldout")
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  keys <- expand.grid(comparison = comparisons, outcome = outcomes, stringsAsFactors = FALSE)
  full_means <- c(-14, -12, 5, 4)
  influence <- keys[rep(seq_len(nrow(keys)), each = length(mice)), ]
  influence$omitted_mouse <- rep(mice, times = nrow(keys))
  influence$contrast <- "average"
  influence$units <- "percentage points"
  influence$full_mean <- rep(full_means, each = length(mice))
  influence$n_paired <- 9L
  influence$omitted_mean <- influence$full_mean + rep(seq(.02, .18, by = .02), times = nrow(keys))
  omissions <- transform(keys, contrast = "average", original_mean_pp = full_means,
    n_paired_original = 9L, omitted_mean_pp = c(-13.1, -11.3, 5.9, 4.2),
    n_paired_omitted = c(9L, 7L, 8L, 9L))
  plot <- module$plot_report_omissions(
    rbind(influence[rev(seq_len(nrow(influence))), ],
      transform(influence[1L, ], comparison = "five_fold_shared", omitted_mean = 90),
      transform(influence[2L, ], contrast = "choice_2", omitted_mean = 91)),
    rbind(omissions[4:1, ], transform(omissions[1L, ], comparison = "five_fold_shared", omitted_mean_pp = 92),
      transform(omissions[2L, ], contrast = "choice_2", omitted_mean_pp = 93))
  )
  stopifnot(inherits(plot, "ggplot"))
  built <- ggplot2::ggplot_build(plot)
  stopifnot(nrow(built$layout$layout) == 4L)
  layers <- support_report_layers(plot, built, "GeomPoint")
  points <- do.call(rbind, lapply(layers, `[`, c("PANEL", "x", "y")))
  estimates <- sort(c(full_means, influence$omitted_mean, omissions$omitted_mean_pp))
  effect_axis <- if (isTRUE(all.equal(as.numeric(sort(points$x)), estimates))) "x" else "y"
  expect_support_values(sort(points[[effect_axis]]), estimates)
  stopifnot(all(table(points$PANEL) == 11L),
            grepl("percentage points", ggplot2::get_labs(plot)[[effect_axis]], ignore.case = TRUE))

  # Match denominators to estimates, including the saved n for the four-session
  # omission. A separately filtered plot layer may choose how to mark each row.
  stopifnot(all(c("comparison", "outcome", "estimate_pp", "n_paired", "omitted_mouse") %in% names(plot$data)))
  for (i in seq_len(nrow(keys))) {
    same_facet <- plot$data$comparison == keys$comparison[i] & plot$data$outcome == keys$outcome[i]
    rows <- plot$data[same_facet, ]
    expected_means <- c(full_means[i], influence$omitted_mean[influence$comparison == keys$comparison[i] &
      influence$outcome == keys$outcome[i]], omissions$omitted_mean_pp[i])
    expected_n <- c(9L, rep(8L, length(mice)), omissions$n_paired_omitted[i])
    panel <- points$PANEL[match(full_means[i], points[[effect_axis]])]
    expect_support_values(sort(points[[effect_axis]][points$PANEL == panel]), sort(expected_means))
    expect_support_values(sort(rows$estimate_pp), sort(expected_means))
    expect_support_values(rows$n_paired[order(rows$estimate_pp)], expected_n[order(expected_means)])
    stopifnot(identical(as.character(rows$omitted_mouse[match(expected_means[2:10], rows$estimate_pp)]), mice))
  }

  # Ordinary cohorts have no approved four-session omission. Preserve the
  # actual leave-one-mouse effects and counts without adding an empty row.
  followup <- influence[influence$omitted_mouse %in% mice[1:3], ]
  followup$n_paired <- 3L
  without_early <- module$plot_report_omissions(followup)
  points <- support_report_layers(without_early, ggplot2::ggplot_build(without_early), "GeomPoint")[[1L]]
  stopifnot(all(table(points$PANEL) == 4L),
            !any(grepl("early", as.character(without_early$data$row), ignore.case = TRUE)))
  expect_support_values(sort(points$x), sort(c(full_means, followup$omitted_mean)))
  stopifnot(all(without_early$data$n_paired[is.na(without_early$data$omitted_mouse)] == 3L),
            all(without_early$data$n_paired[!is.na(without_early$data$omitted_mouse)] == 2L))
}

# Input: support module environment. Checks the two saved design/portion rows
# per mouse, label and outcome, preserving block and distinct session counts.
# Returns invisibly.
test_report_choice4_support <- function(module) {
  expected <- expand.grid(mouse = c("CT001", "CT002"), label = c("criterion-met", "criterion-unmet"),
    outcome = c("switch_persistence", "post_first_correct_accuracy"),
    design = c("whole_session", "five_fold"), stringsAsFactors = FALSE)
  expected$portion <- rep(c("whole", "heldout"), each = 8L)
  expected$position <- 4L
  expected$stratum <- "combined"
  expected$measure <- "choice_probability"
  expected$blocks <- 10L + seq_len(nrow(expected))
  expected$n_sessions <- rep(c(2L, 3L, 4L, 3L), times = 4L)
  # One session can appear under both labels and contributes to multiple fold
  # appearances within a label. The saved distinct n is the table count.
  expected$session_ids <- c("a;b", "a;b;c", "a;b;c;d")[expected$n_sessions - 1L]
  expected$n_session_fold_appearances <- ifelse(expected$design == "five_fold", 12L, expected$n_sessions)
  distractors <- rbind(transform(expected[1L, ], portion = "heldout"),
    transform(expected[9L, ], portion = "whole"), transform(expected[9L, ], portion = "shared"),
    transform(expected[9L, ], design = "ten_fold"), transform(expected[9L, ], position = 3L),
    transform(expected[9L, ], stratum = "left"), transform(expected[9L, ], measure = "retention"))
  observed <- module$report_choice4_support(rbind(distractors, expected[16:1, ]))
  keys <- c("design", "portion", "mouse", "label", "outcome")
  fields <- c(keys, "blocks", "n_sessions")
  stopifnot(is.data.frame(observed), all(fields %in% names(observed)),
            nrow(observed) == nrow(expected), !anyDuplicated(observed[keys]))
  joined <- merge(expected[fields], observed[fields], by = keys)
  stopifnot(nrow(joined) == nrow(expected))
  expect_support_values(joined$blocks.y, joined$blocks.x)
  expect_support_values(joined$n_sessions.y, joined$n_sessions.x)
}

# Inputs: none. Runs the three fixture checks in an isolated module
# environment. Returns invisibly and exits nonzero on failure.
test_context_switch_report_support <- function() {
  module <- new.env(parent = globalenv())
  source("src/Rcode/plot_context_switch_report_support.R", local = module)
  test_report_split_averages(module)
  test_report_omissions(module)
  test_report_choice4_support(module)
}

if (sys.nframe() == 0L) test_context_switch_report_support()
