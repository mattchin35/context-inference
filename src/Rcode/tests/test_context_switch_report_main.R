# Semantic checks for the six main report builders using saved-table schemas.

# Input: a ggplot and optional character vector of geom classes. Returns one
# built data frame per matching layer, with coordinates in plotted axis units.
main_report_layers <- function(plot, geoms = NULL) {
  stopifnot(inherits(plot, "ggplot"))
  built <- ggplot2::ggplot_build(plot)
  if (is.null(geoms)) return(built$data)
  selected <- vapply(plot$layers, function(layer) inherits(layer$geom, geoms), logical(1))
  built$data[selected]
}

# Inputs: equal-length numeric vectors in the same units. Returns invisibly
# after checking the values to floating-point tolerance.
expect_main_values <- function(observed, expected) {
  stopifnot(isTRUE(all.equal(as.numeric(observed), as.numeric(expected), tolerance = 1e-10)))
}

# Input: main report module environment. Checks trial-index coordinates and
# annotation contents for a shuffled worked block. Returns invisibly.
test_report_trial_strip <- function(module) {
  trials <- data.frame(
    cur_trial = 8:15, cur_trial_in_block = c(2L, 0:5, 0L),
    cur_block = c(2L, rep(3L, 6L), 4L),
    state = c("right_patch", rep("left_patch", 6L), "right_patch"),
    state_int = c(0L, rep(1L, 6L), 0L),
    action = c(0L, 0L, 0L, 0L, 1L, 0L, 1L, 1L),
    correct = c(1L, 0L, 0L, 0L, 1L, 0L, 1L, 0L),
    reward = c(1L, 0L, 0L, 0L, 0L, 0L, 1L, 0L),
    experimenter_reward_given = 0L, trial_outcome = "choice",
    session_ID = "CT024_2026-06-09_143852"
  )
  plot <- module$plot_report_trial_strip(trials[c(6L, 1L, 4L, 8L, 2L, 7L, 5L, 3L), ], 3L)
  layers <- main_report_layers(plot, c("GeomText", "GeomLabel"))
  labels <- do.call(rbind, lapply(layers, `[`, c("x", "y", "label")))
  labels$label <- tolower(trimws(as.character(labels$label)))

  choices <- labels[labels$label %in% c("r", "right", "l", "left") & labels$x %in% 9:14, ]
  choices <- choices[order(choices$x), ]
  expect_main_values(choices$x, 9:14)
  stopifnot(identical(substr(choices$label, 1L, 1L), c("r", "r", "r", "l", "r", "l")))
  correct <- grepl("^correct$", labels$label)
  rewarded <- grepl("^reward(ed)?$", labels$label)
  unrewarded <- grepl("^(unrewarded|omission|no reward)$", labels$label)
  expect_main_values(sort(labels$x[correct]), c(12L, 14L))
  expect_main_values(labels$x[rewarded], 14L)
  stopifnot(12L %in% labels$x[unrewarded],
            any(grepl("block entry", labels$label[labels$x == 9L])),
            any(grepl("first correct", labels$label[labels$x == 12L])),
            any(grepl("next choice|post.anchor|choice 1", labels$label[labels$x == 13L])))
  # Annotation rows must be inside the panel so they survive PNG clipping.
  anchors <- grepl("block entry|first correct|next choice|post.anchor|choice 1", labels$label)
  panel_top <- ggplot2::ggplot_build(plot)$layout$panel_params[[1L]]$y.range[2L]
  stopifnot(all(labels$y[anchors] < panel_top))
  descriptions <- tolower(paste(c(labels$label, unlist(ggplot2::get_labs(plot))), collapse = " "))
  stopifnot(grepl("previous.*right", descriptions), grepl("new.*left", descriptions))
}

# Input: main report module environment. Checks side-specific saved fit ranges,
# coordinate multiplicity across both views and the highlighted block.
# Returns invisibly.
test_report_example_fit <- function(module) {
  rows <- data.frame(
    row_type = rep(c("block", "fit_line"), c(5L, 4L)),
    block_ix = c(1:5, rep(NA_integer_, 4L)), side = c("left", "right", "left", "right", "left",
                                                    "left", "left", "right", "right"),
    nrew = c(1L, 0L, 1L, 5L, 4L, 1L, 4L, 0L, 5L),
    tts = c(3L, 1L, 3L, 2L, 1L, rep(NA_integer_, 4L)),
    predicted_tts = c(rep(NA_real_, 5L), rep(1.62, 4L)),
    model_formula = "rewards_plus_side", lambda_choice = "lambda.min",
    mouse = "CT024", session = "CT024_2026-06-09_143852", fit_status = "ok"
  )
  plot <- module$plot_report_example_fit(rbind(
    transform(rows, lambda_choice = "lambda.1se", nrew = nrew + 30L),
    rows,
    transform(rows, model_formula = "rewards_x_side", nrew = nrew + 60L)
  ), 3L)
  points <- main_report_layers(plot, "GeomPoint")
  observations <- points[[which(vapply(points, nrow, integer(1)) == 4L)]]
  expect_main_values(sort(observations$x), c(0, 1, 4, 5))
  stopifnot(observations$size[observations$x == 1] > max(observations$size[observations$x != 1]))
  size_scale <- ggplot2::ggplot_build(plot)$plot$scales$get_scales("size")
  expect_main_values(size_scale$get_breaks(), c(1, 2))
  left_panel <- observations$PANEL[observations$x == 1]
  right_panel <- observations$PANEL[observations$x == 0]
  stopifnot(left_panel != right_panel)
  highlight <- points[vapply(points, nrow, integer(1)) == 1L]
  stopifnot(any(vapply(highlight, function(layer) {
    layer$PANEL == left_panel && layer$x == 1 && layer$y == 3
  }, logical(1))))
  lines <- main_report_layers(plot, c("GeomLine", "GeomPath", "GeomSegment"))
  endpoints <- do.call(rbind, lapply(lines, `[`, c("PANEL", "x", "y")))
  for (line in lines) {
    if (!"xend" %in% names(line)) next
    endpoints <- rbind(endpoints, data.frame(PANEL = line$PANEL, x = line$xend, y = line$yend))
  }
  expect_main_values(sort(endpoints$x[endpoints$PANEL == left_panel]), c(1, 4))
  expect_main_values(sort(endpoints$x[endpoints$PANEL == right_panel]), c(0, 5))
  expect_main_values(endpoints$y, rep(1.62, 4L))
  marks <- main_report_layers(plot, c("GeomText", "GeomLabel"))
  stopifnot(any(vapply(marks, function(layer) {
    any(layer$PANEL == left_panel & layer$x == 1 & grepl("^(block )?3$", layer$label, ignore.case = TRUE))
  }, logical(1))))

  # A right-side block at the left-side highlight coordinate must add to its count.
  combined_rows <- rbind(rows, transform(rows[1L, ], block_ix = 6L, side = "right"))
  combined <- module$plot_report_example_fit(combined_rows, 3L, by_side = FALSE)
  stopifnot(nrow(ggplot2::ggplot_build(combined)$layout$layout) == 1L,
            sum(combined$data$n_blocks) == 6L,
            combined$data$n_blocks[combined$data$nrew == 1L & combined$data$tts == 3L] == 3L)
  combined_lines <- main_report_layers(combined, "GeomLine")[[1L]]
  stopifnot(length(unique(combined_lines$group)) == 2L)
  expect_main_values(sort(combined_lines$x), c(0, 1, 4, 5))
  expect_main_values(combined_lines$y, rep(1.62, 4L))
}

# Input: main report module environment. Checks signed slopes in choices per
# previous reward, coordinate counts and strict cutoff boundaries. Returns invisibly.
test_report_penalty_slopes <- function(module) {
  pairs <- data.frame(
    mouse = c("CT001", "CT002", "CT001", "CT002", "CT002", "CT001"),
    session = c("zero_a", "zero_b", "shared_id", "shared_id", "edge", "positive"),
    minimum = c(0, 0, -.5, .5, -.8, .2), one_se = c(0, 0, -.5, .25, .5, -.49)
  )
  keys <- pairs[c("mouse", "session")]
  rows <- rbind(
    transform(keys, lambda_choice = "lambda.min", average_reward_slope = pairs$minimum),
    transform(keys, lambda_choice = "lambda.1se", average_reward_slope = pairs$one_se)
  )
  rows$status <- "ok"
  rows$model_formula <- "rewards_plus_side"
  rows$slope_pass <- abs(rows$average_reward_slope) < .5
  rows <- rbind(rows, transform(rows[1:2, ], model_formula = "rewards_x_side", average_reward_slope = 8),
                transform(rows[3:4, ], status = "unavailable", average_reward_slope = 9))
  plot <- module$plot_report_penalty_slopes(rows[c(5:1, 12:6, 16:13), ])
  points <- main_report_layers(plot, "GeomPoint")
  plotted <- points[[which(vapply(points, nrow, integer(1)) == 5L)]]
  plotted <- plotted[order(plotted$x), ]
  expect_main_values(plotted$x, c(-.8, -.5, 0, .2, .5))
  expect_main_values(plotted$y, c(.5, -.5, 0, -.49, .25))
  stopifnot(plotted$size[3L] > max(plotted$size[-3L]))
  multiplicity <- ifelse(plotted$x == 0 & plotted$y == 0, 2L, 1L)
  stopifnot(sum(multiplicity[abs(plotted$x) < .5]) == 3L,
            sum(multiplicity[abs(plotted$y) < .5]) == 4L)
  layers <- main_report_layers(plot)
  expect_main_values(sort(unlist(lapply(layers, `[[`, "xintercept"))), c(-.5, .5))
  expect_main_values(sort(unlist(lapply(layers, `[[`, "yintercept"))), c(-.5, .5))
  marks <- main_report_layers(plot, c("GeomText", "GeomLabel"))
  stopifnot(any(vapply(marks, function(layer) any(grepl("\\b2\\b", layer$label)), logical(1))))

  strict <- module$plot_report_penalty_slopes(rows, abs_slope_limit = .25, slope_inclusive = FALSE)
  inclusive <- module$plot_report_penalty_slopes(rows, abs_slope_limit = .25, slope_inclusive = TRUE)
  for (updated in list(strict, inclusive)) {
    guides <- main_report_layers(updated)
    expect_main_values(sort(unlist(lapply(guides, `[[`, "xintercept"))), c(-.25, .25))
    expect_main_values(sort(unlist(lapply(guides, `[[`, "yintercept"))), c(-.25, .25))
  }
  strict_text <- paste(unlist(ggplot2::get_labs(strict)), collapse = " ")
  inclusive_text <- paste(unlist(ggplot2::get_labs(inclusive)), collapse = " ")
  stopifnot(grepl("strict", strict_text, ignore.case = TRUE),
            grepl("inclusive|inclusively", inclusive_text, ignore.case = TRUE),
            !identical(strict_text, inclusive_text))
}

# Input: main report module environment. Checks feature values in choices or
# choices per previous reward and both worked-session marks. Returns invisibly.
test_report_rule_features <- function(module) {
  example_ids <- c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121")
  features <- data.frame(
    mouse = rep(c("CT024", "CT024", "CT025"), times = 4L),
    session = rep(c(example_ids, "CT025_other"), times = 4L),
    label = rep(c("criterion-met", "criterion-unmet", "criterion-met"), times = 4L),
    feature = rep(c("B", "A", "residual_iqr", "residual_sd"), each = 3L),
    feature_name = rep(c("Reward slope", "Intercept", "Residual IQR", "Residual SD"), each = 3L),
    value = c(0, .187, -.24, 1.62, 3.41, 2.9, 1, 3.53, 2.6, 7, 8, 9)
  )
  cutoffs <- data.frame(feature = c("B", "B", "A", "residual_iqr"), cutoff = c(-.5, .5, 4, 3))
  plot <- module$plot_report_rule_features(features, cutoffs, example_ids)
  points <- main_report_layers(plot, "GeomPoint")
  observations <- points[[which(vapply(points, nrow, integer(1)) == 9L)]]
  stopifnot(length(unique(observations$PANEL)) == 3L)
  expect_main_values(sort(observations$y), sort(features$value[features$feature != "residual_sd"]))
  guides <- main_report_layers(plot, "GeomHline")
  expect_main_values(sort(unlist(lapply(guides, `[[`, "yintercept"))), c(-.5, .5, 3, 4))
  marks <- main_report_layers(plot, c("GeomPoint", "GeomText", "GeomLabel"))
  expected <- features$value[features$session %in% example_ids & features$feature != "residual_sd"]
  # The examples may share a layer or each have their own marking layer.
  marks <- marks[vapply(marks, nrow, integer(1)) < 9L]
  marked_values <- unique(unlist(lapply(marks, `[[`, "y")))
  expect_main_values(sort(marked_values), sort(expected))

  alternate <- rbind(features, transform(subset(features, feature == "A"),
    feature = "median_tts", feature_name = "Observed median", value = c(1, 4, 2)),
    transform(subset(features, feature == "residual_iqr"), feature = "pct_tts_gt5",
      feature_name = "TTS above 5 (%)", value = c(0, 25, 5)))
  cutoffs <- data.frame(feature = c("B", "B", "median_tts", "pct_tts_gt5"), cutoff = c(-.25, .25, 5, 15))
  updated <- module$plot_report_rule_features(alternate, cutoffs, example_ids)
  points <- main_report_layers(updated, "GeomPoint")
  observations <- points[[which(vapply(points, nrow, integer(1)) == 9L)]]
  stopifnot(length(unique(observations$PANEL)) == 3L)
  expect_main_values(sort(observations$y), c(-.24, 0, 0, .187, 1, 2, 4, 5, 25))
  guides <- main_report_layers(updated, "GeomHline")
  expect_main_values(sort(unlist(lapply(guides, `[[`, "yintercept"))), c(-.25, .25, 5, 15))
}

# Input: sourced main module. Build shuffled fit-eligible blocks and verified
# producer/engagement-shaped details. Check chronological tie breaks and the
# distinct recorded event IDs for the accuracy and latency illustrations.
test_report_example_selection <- function(module) {
  ids <- c("ZA884_2026-06-10_120000", "ZA884_2026-06-10_120000_copy", "ZB885_2026-06-10_120000",
           "ZA884_2026-06-08_120000", "ZA884_2026-06-08_120000_copy", "ZA884_2026-06-01_120000",
           "ZB885_2026-06-09_120000")
  labels <- data.frame(mouse = sub("_.*", "", ids), session = ids,
    session_start = as.POSIXct(c(rep("2026-06-10 12:00:00", 3L), rep("2026-06-08 12:00:00", 2L),
      "2026-06-01 12:00:00", "2026-06-09 12:00:00"), tz = "UTC"),
    label = c(rep("criterion-met", 3L), rep("criterion-unmet", 4L)))
  blocks <- merge(labels[1:3, c("mouse", "session")], data.frame(block_ix = c(9L, 4L), side = "left"))
  trials <- data.frame(cur_trial = 90:95, trial_cur_block = c(3L, rep(4L, 5L)),
    block_ix = c(3L, rep(4L, 5L)), correct_side = c("right", rep("left", 5L)),
    action = c("0", "0", "1", "no_choice", "1", "1"),
    correct = c(TRUE, FALSE, TRUE, NA, TRUE, TRUE), reward = c(1L, 0L, 0L, NA, 1L, 1L),
    experimenter_reward_given = 0L, start_time = 1200 + 90:95,
    choice_time = 1200.25 + c(90:92, NA, 94:95),
    state = c("right_patch", rep("left_patch", 5L)), state_int = c(0L, rep(1L, 5L)))
  accuracy <- transform(trials, choice_trial_after_first_correct = c(0L, NA, 0L, NA, 1L, 2L),
    include_block_in_session_metric = TRUE, include_trial_in_session_metric = c(TRUE, FALSE, TRUE, FALSE, TRUE, TRUE))
  persistence <- transform(trials[-1L, ], previous_context_side = "right", current_context_side = "left",
    choice_trial_after_switch = c(1L, 2L, NA, NA, NA), stay = c(TRUE, FALSE, NA, NA, NA),
    include_block_in_session_metric = TRUE, include_trial_in_session_metric = c(TRUE, TRUE, FALSE, FALSE, FALSE))
  detail <- setNames(lapply(ids[1:3], function(id) {
    timing <- transform(trials, mouse = sub("_.*", "", id), session = id)
    list(accuracy = accuracy, persistence = persistence, timing = timing)
  }), ids[1:3])
  example <- module$select_report_example(labels[7:1, ], blocks, detail, override = NULL)
  stopifnot(identical(example$met_session, ids[1L]), identical(example$unmet_session, ids[4L]),
            example$block_ix == 4L, example$anchor_trial == 92L, example$next_choice_trial == 94L,
            identical(example$post_omission_latency, FALSE))
  plot <- module$plot_report_trial_strip(example$trials, example$block_ix)
  marks <- do.call(rbind, main_report_layers(plot, c("GeomText", "GeomLabel")))
  stopifnot(identical(as.numeric(marks$x[marks$label == "Next choice"]), 94))

  # Remove the intervening attempt from the verified timing rows only after
  # giving the next choice an immediate recorded trial ID in both sources.
  adjacent <- detail
  adjacent[[ids[1L]]]$timing <- adjacent[[ids[1L]]]$timing[-4L, ]
  for (kind in c("accuracy", "timing")) {
    current <- adjacent[[ids[1L]]][[kind]]
    current$cur_trial[current$cur_trial == 94L] <- 93L
    if (kind == "accuracy") current <- current[!is.na(current$action) & current$action != "no_choice", ]
    adjacent[[ids[1L]]][[kind]] <- current
  }
  example <- module$select_report_example(labels, blocks, adjacent,
    override = list(met_session = ids[1L], unmet_session = ids[6L], block_ix = 4L))
  stopifnot(identical(example$unmet_session, ids[6L]), isTRUE(example$post_omission_latency),
            example$next_choice_trial == 93L)
  unavailable <- module$select_report_example(labels[1:3, ], blocks, detail, override = NULL)
  stopifnot(is.null(unavailable$met_session), nzchar(unavailable$reason))
}

# Input: main report module environment. Checks one colored point at each
# recorded within-mouse session index. Returns invisibly.
test_report_timeline <- function(module) {
  points <- data.frame(
    mouse = c("CT001", "CT002", "CT001", "CT002", "CT001"),
    session = c("one_a", "two_a", "one_b", "two_b", "one_c"),
    session_date = as.Date(c("2026-05-01", "2026-05-03", "2026-05-08", "2026-05-06", "2026-05-17")),
    session_order = c(1L, 1L, 2L, 2L, 3L),
    label = c("criterion-met", "criterion-unmet", "criterion-unmet", "criterion-met", "criterion-met")
  )
  plot <- module$plot_report_timeline(points[c(4L, 5L, 2L, 3L, 1L), ])
  plotted <- do.call(rbind, main_report_layers(plot, "GeomPoint"))
  stopifnot(nrow(plotted) == nrow(points))
  by_mouse <- split(plotted, interaction(plotted$PANEL, plotted$y, drop = TRUE))
  stopifnot(length(by_mouse) == 2L)
  row_counts <- vapply(by_mouse, nrow, integer(1))
  longer <- by_mouse[[which(row_counts == 3L)]]
  shorter <- by_mouse[[which(row_counts == 2L)]]
  expect_main_values(sort(longer$x), 1:3)
  expect_main_values(sort(shorter$x), 1:2)
  stopifnot(longer$colour[longer$x == 1] == longer$colour[longer$x == 3],
            longer$colour[longer$x == 2] == shorter$colour[shorter$x == 1],
            longer$colour[longer$x == 1] != longer$colour[longer$x == 2])
}

# Input: main report module environment. Checks both outcomes' saved average
# met-minus-unmet differences in percentage points. Returns invisibly.
test_report_choice_averages <- function(module) {
  averages <- data.frame(
    mouse = rep(c("CT001", "CT002"), times = 2L),
    outcome = rep(c("switch_persistence", "post_first_correct_accuracy"), each = 2L),
    position = NA_integer_, difference_pp = c(-13.5, -7.2, 4.1, 6.2),
    contrast = "average", rule_id = "fitted_primary", rule_version = "1"
  )
  distractors <- transform(averages, contrast = "choice_4", position = 4L, difference_pp = 40)
  plot <- module$plot_report_choice_averages(rbind(distractors, averages[c(4L, 1L, 3L, 2L), ]))
  points <- do.call(rbind, main_report_layers(plot, "GeomPoint"))
  stopifnot(nrow(points) == nrow(averages))
  expected <- sort(averages$difference_pp)
  horizontal <- isTRUE(all.equal(as.numeric(sort(points$x)), expected))
  expect_main_values(if (horizontal) sort(points$x) else sort(points$y), expected)
  layers <- main_report_layers(plot)
  axis <- if (horizontal) "xintercept" else "yintercept"
  stopifnot(0 %in% unlist(lapply(layers, `[[`, axis)))
}

# Inputs: none. Sources the builders into an isolated environment and runs
# each fixture check. Returns invisibly, with a nonzero exit on failure.
test_context_switch_report_main <- function() {
  module <- new.env(parent = globalenv())
  source("src/Rcode/plot_context_switch_report_main.R", local = module)
  test_report_trial_strip(module)
  test_report_example_fit(module)
  test_report_penalty_slopes(module)
  test_report_rule_features(module)
  test_report_example_selection(module)
  test_report_timeline(module)
  test_report_choice_averages(module)
}

if (sys.nframe() == 0L) test_context_switch_report_main()
