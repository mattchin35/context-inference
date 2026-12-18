# Standalone checks for report data and rendering from E3 saved tables.

run_engagement_report_fixture <- function(runner, module, fixture, output_root) {
  runner$invoke_engagement_cli("src/Rcode/run_context_switch_engagement.R", fixture, output_root,
                               c("--session-id", fixture$pilot_id))
  pilot_path <- list.dirs(output_root, recursive = FALSE, full.names = TRUE)
  stopifnot(length(pilot_path) == 1L)

  cohort_path <- module$run_context_switch_engagement_batch(
    fixture$cohort_dir, fixture$classification_run, output_root, workers = 1L
  )
  list(pilot = pilot_path, cohort = cohort_path)
}

# Input: E3 cohort tables. Returns long paired group means for the six overview
# endpoints, with one row per mouse, endpoint, and criterion label.
expected_report_overview <- function(tables) {
  endpoints <- c("overall_median", "overall_iqr", "first_correct", "after_reward",
                 "after_omission", "after_incorrect")
  differences <- tables$mouse_differences
  differences <- differences[differences$endpoint %in% endpoints & is.finite(differences$difference_s), ]
  data.frame(
    mouse = rep(differences$mouse, 2L),
    endpoint = rep(differences$endpoint, 2L),
    label = rep(c("criterion-met", "criterion-unmet"), each = nrow(differences)),
    value_s = c(differences$mean_met_s, differences$mean_unmet_s),
    n_sessions = c(differences$n_met, differences$n_unmet)
  )
}

# Input: a grid grob from the rendered plot. Returns its text as a character
# vector, including text in nested facet labels.
engagement_plot_text <- function(grob) {
  if (inherits(grob, "text")) return(as.character(grob$label))
  unlist(lapply(c(grob$grobs, as.list(grob$children)), engagement_plot_text), use.names = FALSE)
}

# Input: a ggplot object. Returns the drawn top facet labels in reading order.
engagement_plot_strips <- function(plot) {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  drawn <- ggplot2::ggplotGrob(plot)
  strips <- which(grepl("^strip-t-", drawn$layout$name))
  strips <- strips[order(drawn$layout$t[strips], drawn$layout$l[strips])]
  vapply(drawn$grobs[strips], function(strip) {
    paste(engagement_plot_text(strip), collapse = " ")
  }, character(1))
}

# Input: the sourced engagement report module. Checks that the six overview
# facets show saved paired inference in ms and preserve paired support.
# The seventh comparison belongs to the caption. Returns invisibly.
test_engagement_overview_plot <- function(report) {
  endpoints <- c("overall_median", "overall_iqr", "first_correct", "after_reward",
                 "after_omission", "after_incorrect", "post_omission_minus_reward")
  inference <- data.frame(
    endpoint = endpoints, family = c("primary", rep("secondary", 6L)),
    n_paired = c(2L, 2L, 2L, 0L, 2L, 1L, 2L),
    mean_difference_s = c(.050, -.120, .275, NA, .190, .340, .183),
    ci_lower_s = c(-.065, -.222, .102, NA, .079, NA, .081),
    ci_upper_s = c(.165, -.018, .448, NA, .301, NA, .285),
    d_z = c(.34, -1.23, 1.74, NA, 1.31, NA, 1.35),
    p_t_raw = c(.3386, .010, .008, NA, .003, NA, .004),
    p_t_holm = c(.3386, .030, .032, NA, .018, NA, .020),
    p_wilcoxon_holm = c(.5, .6, .7, NA, .8, NA, .9)
  )
  differences <- data.frame(
    endpoint = rep(endpoints, each = 2L), mouse = rep(c("CT001", "CT002"), 7L),
    mean_met_s = .7, mean_unmet_s = .6, difference_s = .1, n_met = 2L, n_unmet = 3L
  )
  # One mouse has a met value only. Neither mouse can be paired after reward.
  unpaired <- differences$endpoint == "after_reward" |
    (differences$endpoint == "after_incorrect" & differences$mouse == "CT002")
  differences$mean_unmet_s[unpaired] <- NA_real_
  differences$difference_s[unpaired] <- NA_real_
  differences$n_unmet[unpaired] <- 0L
  second <- differences$endpoint == "overall_median" & differences$mouse == "CT002"
  differences$mean_met_s[second] <- .72
  differences$mean_unmet_s[second] <- .66
  differences$difference_s[second] <- .06
  differences <- rbind(differences, transform(differences[1L, ],
    mouse = "CT003", mean_met_s = 5, mean_unmet_s = NA_real_, difference_s = NA_real_, n_unmet = 0L))

  support <- data.frame(
    scope = "paired", label = rep(c("criterion-met", "criterion-unmet"), 8L),
    endpoint = rep(c(endpoints, "post_omission_minus_reward"), each = 2L),
    measure = rep(c("all_choices", "all_choices", "first_correct", "after_reward",
                    "after_omission", "after_incorrect", "n_post_omission",
                    "n_post_reward"), each = 2L),
    n_sessions = c(14L, 9L, 12L, 8L, 11L, 7L, 0L, 0L,
                   10L, 6L, 5L, 4L, 8L, 6L, 8L, 6L),
    total_count = c(140L, 90L, 120L, 80L, 110L, 70L, 0L, 0L,
                    100L, 60L, 50L, 40L, 80L, 60L, 160L, 120L)
  )
  support <- rbind(transform(support[1L, ], scope = "descriptive", n_sessions = 999L), support)
  support <- support[-which(support$endpoint == "after_incorrect" & support$label == "criterion-unmet"), ]
  plot <- report$plot_engagement_overview(differences[c(7:15, 1:6), ],
    inference[c(7L, 5L, 3L, 1L, 6L, 4L, 2L), ], support[nrow(support):1L, ])
  stopifnot(inherits(plot, "ggplot"))
  strips <- engagement_plot_strips(plot)
  titles <- c("All choices: median", "All choices: IQR", "First correct choice",
              "After reward", "After omission", "After incorrect choice")
  stopifnot(length(strips) == 6L, all(startsWith(strips, titles)),
            !any(grepl("999|omission minus reward", strips, ignore.case = TRUE)))

  expected_stats <- list(
    c("+50 ms", "-65", "+165", "+0.34", "\\b0\\.3386?\\b"),
    c("-120 ms", "-222", "-18", "-1.23", "\\b0\\.030*\\b"),
    c("+275 ms", "+102", "+448", "+1.74", "\\b0\\.032\\b"),
    c("unavailable"),
    c("+190 ms", "+79", "+301", "+1.31", "\\b0\\.018\\b"),
    c("+340 ms", "unavailable")
  )
  for (i in seq_along(strips)) {
    expected <- expected_stats[[i]]
    if (i %in% c(1L, 2L, 3L, 5L)) {
      stopifnot(all(vapply(expected[1:4], grepl, logical(1), x = strips[i], fixed = TRUE)),
                grepl(expected[5L], strips[i]))
    } else {
      stopifnot(all(vapply(expected, grepl, logical(1), x = strips[i], fixed = TRUE)))
    }
  }
  stopifnot(grepl("n=2 mice", strips[1L], fixed = TRUE),
            grepl("14 sessions/140 trials", strips[1L], fixed = TRUE),
            grepl("9 sessions/90 trials", strips[1L], fixed = TRUE),
            grepl("0 sessions/0 trials", strips[4L], fixed = TRUE),
            grepl("Unmet: unavailable", strips[6L], fixed = TRUE))

  built <- ggplot2::ggplot_build(plot)
  point_layers <- vapply(plot$layers, function(layer) inherits(layer$geom, "GeomPoint"), logical(1))
  inherited <- vapply(plot$layers, function(layer) isTRUE(layer$inherit.aes), logical(1))
  points <- do.call(rbind, built$data[point_layers & inherited])
  stopifnot(identical(tabulate(as.integer(points$PANEL), nbins = 6L), c(4L, 4L, 4L, 0L, 4L, 2L)))
  line_layers <- vapply(plot$layers, function(layer) inherits(layer$geom, "GeomLine"), logical(1))
  lines <- do.call(rbind, built$data[line_layers])
  stopifnot(identical(tabulate(as.integer(lines$PANEL), nbins = 6L), c(4L, 4L, 4L, 0L, 4L, 2L)))

  bars_layer <- vapply(plot$layers, function(layer) inherits(layer$geom, "GeomErrorbar"), logical(1))
  stopifnot(sum(bars_layer) == 1L, sum(point_layers & !inherited) == 1L)
  bars <- built$data[[which(bars_layer)]]
  means <- built$data[[which(point_layers & !inherited)]]
  stopifnot(identical(tabulate(as.integer(bars$PANEL), nbins = 6L), c(2L, 2L, 2L, 0L, 2L, 0L)),
            identical(tabulate(as.integer(means$PANEL), nbins = 6L), c(2L, 2L, 2L, 0L, 2L, 2L)))
  first_bars <- bars[as.integer(bars$PANEL) == 1L, ]
  first_bars <- first_bars[order(first_bars$x), ]
  first_means <- means[as.integer(means$PANEL) == 1L, ]
  expected_means <- c(.71, .63)
  margin <- stats::qt(.975, 1L) * c(.01, .03)
  stopifnot(isTRUE(all.equal(first_means$y[order(first_means$x)], expected_means)),
            isTRUE(all.equal(first_bars$ymin, expected_means - margin)),
            isTRUE(all.equal(first_bars$ymax, expected_means + margin)))

  caption <- paste(strsplit(tolower(ggplot2::get_labs(plot)$caption), "\\s+")[[1L]], collapse = " ")
  stopifnot(grepl("pointwise 95%", caption, fixed = TRUE),
            grepl("paired t", caption, fixed = TRUE),
            grepl("overall median.*primary.*raw.*holm", caption),
            grepl("(six|6) secondary", caption),
            grepl("omission.minus.reward", caption),
            all(vapply(c("+183 ms", "+81", "+285", "+1.35"), grepl, logical(1), x = caption, fixed = TRUE)),
            grepl("\\b0\\.020*\\b", caption))

  descriptive <- report$engagement_report_facet_labels(inference, support)
  stopifnot(length(descriptive) == 7L, !any(grepl("CI|d_z|Holm|p =", descriptive)),
            grepl("omission 8 sessions/80 trials", descriptive[["post_omission_minus_reward"]], fixed = TRUE),
            grepl("reward 8 sessions/160 trials", descriptive[["post_omission_minus_reward"]], fixed = TRUE))
  invisible(NULL)
}

test_engagement_report_data <- function(report, pilot_dir, cohort_dir) {
  pilot <- report$context_switch_engagement_report_data(pilot_dir)
  cohort <- report$context_switch_engagement_report_data(cohort_dir)
  pilot_tables <- lapply(c("session_selections", "session_counts", "support"), function(name) {
    utils::read.csv(file.path(pilot_dir, paste0(name, ".csv")))
  })
  names(pilot_tables) <- c("session_selections", "session_counts", "support")
  cohort_tables <- lapply(c("session_selections", "session_counts", "mouse_differences",
                            "inference", "support"), function(name) {
    utils::read.csv(file.path(cohort_dir, paste0(name, ".csv")))
  })
  names(cohort_tables) <- c("session_selections", "session_counts", "mouse_differences",
                            "inference", "support")

  expected_selections <- pilot_tables$session_selections
  expected_selections <- expected_selections[match(c("all_choices", "first_choice", "first_correct",
    "after_first_correct", "after_reward", "after_omission", "after_incorrect", "side_switch", "side_repeat"),
    expected_selections$selection), ]
  expected_overview <- expected_report_overview(cohort_tables)
  expected_differences <- cohort_tables$mouse_differences

  stopifnot(
    identical(pilot$pilot_sessions$selection, expected_selections$selection),
    identical(pilot$pilot_sessions$n_timed, expected_selections$n_timed),
    isTRUE(all.equal(pilot$pilot_sessions$median_s, expected_selections$median_s,
                     check.attributes = FALSE)),
    isTRUE(all.equal(pilot$pilot_sessions$iqr_s, expected_selections$iqr_s,
                     check.attributes = FALSE)),
    identical(pilot$pairing_status, "unavailable: single session"),
    is.data.frame(cohort$overview), nrow(cohort$overview) == nrow(expected_overview),
    setequal(names(cohort$overview), c("mouse", "endpoint", "label", "value_s", "n_sessions", "n_paired_mice")),
    identical(cohort$overview$mouse, expected_overview$mouse),
    identical(cohort$overview$endpoint, expected_overview$endpoint),
    identical(cohort$overview$label, expected_overview$label),
    isTRUE(all.equal(cohort$overview$value_s, expected_overview$value_s, check.attributes = FALSE)),
    identical(cohort$overview$n_sessions, expected_overview$n_sessions),
    identical(cohort$overview$n_paired_mice,
              cohort_tables$inference$n_paired[match(cohort$overview$endpoint, cohort_tables$inference$endpoint)]),
    setequal(unique(cohort$overview$endpoint), c("overall_median", "overall_iqr", "first_correct",
      "after_reward", "after_omission", "after_incorrect")),
    nrow(cohort$mouse_differences) == 7L * length(unique(expected_differences$mouse)),
    identical(cohort$mouse_differences$endpoint, expected_differences$endpoint),
    isTRUE(all.equal(cohort$mouse_differences$difference_s, expected_differences$difference_s,
                     check.attributes = FALSE)),
    all(c("label", "selection", "median_count", "min_count", "max_count",
          "n_post_omission", "n_post_reward", "n_uncoded", "n_no_choice", "n_incomplete",
          "n_manual_reward", "manual_reward_denominator") %in% names(cohort$companion_table)),
    identical(cohort$unit, "seconds"),
    all(grepl("seconds", cohort$figure_captions, ignore.case = TRUE))
  )
  invisible(NULL)
}

test_engagement_report_rendering <- function(report, pilot_dir, cohort_dir) {
  pilot_files <- report$plot_context_switch_engagement(pilot_dir)
  cohort_files <- report$plot_context_switch_engagement(cohort_dir)
  stopifnot(
    identical(names(pilot_files), c("pilot_sessions", "companion_table")),
    identical(names(cohort_files), c("cohort_overview", "mouse_differences", "companion_table")),
    all(file.exists(unlist(pilot_files, use.names = FALSE))),
    all(file.exists(unlist(cohort_files, use.names = FALSE))),
    all(file.info(unlist(pilot_files, use.names = FALSE))$size > 0),
    all(file.info(unlist(cohort_files, use.names = FALSE))$size > 0),
    all(grepl("\\.png$", unlist(pilot_files, use.names = FALSE))),
    all(grepl("\\.png$", unlist(cohort_files, use.names = FALSE)))
  )
  invisible(NULL)
}

# Input: report module and completed synthetic cohort directory. Checks that
# session points and quartiles in seconds feed a separate PNG. Returns NULL.
test_engagement_session_cloud <- function(report, cohort_dir) {
  selections <- data.frame(
    mouse = c(rep("CT001", 7L), "CT002", rep("CT001", 4L)),
    session = paste0("session_", seq_len(12L)),
    label = c(rep("criterion-met", 4L), rep("criterion-unmet", 2L),
              rep("criterion-met", 4L), rep("criterion-unmet", 2L)),
    selection = c(rep("all_choices", 6L), "after_reward", "all_choices", rep("after_reward", 4L)),
    median_s = c(0.1, 0.2, 0.4, 0.9, 0.5, 1.5, 9, 0, 1, 3, 2, 6)
  )
  data <- report$engagement_session_cloud_data(selections)
  groups <- data$groups
  met <- groups[groups$mouse == "CT001" & groups$label == "criterion-met", ]
  unmet <- groups[groups$mouse == "CT001" & groups$label == "criterion-unmet", ]
  singleton <- groups[groups$mouse == "CT002", ]
  stopifnot(identical(data$points$session, selections$session[selections$selection == "all_choices"]),
            nrow(groups) == 3L,
            isTRUE(all.equal(c(met$q1_s, met$median_s, met$q3_s), c(0.175, 0.3, 0.525))),
            isTRUE(all.equal(c(unmet$q1_s, unmet$median_s, unmet$q3_s), c(0.75, 1, 1.25))),
            met$plot_y > unmet$plot_y, singleton$median_s == 0,
            is.na(singleton$q1_s), is.na(singleton$q3_s))

  reward <- report$engagement_session_cloud_data(selections, "after_reward")
  met <- reward$groups[reward$groups$label == "criterion-met", ]
  unmet <- reward$groups[reward$groups$label == "criterion-unmet", ]
  stopifnot(identical(reward$points$session, selections$session[selections$selection == "after_reward"]),
            identical(reward$points$median_s, c(9, 1, 3, 2, 6)),
            identical(c(met$q1_s, met$median_s, met$q3_s), c(2, 3, 6)),
            identical(c(unmet$q1_s, unmet$median_s, unmet$q3_s), c(3, 4, 5)))

  paired_path <- file.path(cohort_dir, "engagement_mouse_differences.png")
  paired_hash <- tools::md5sum(paired_path)
  path <- report$plot_context_switch_engagement_session_cloud(cohort_dir)
  stopifnot(identical(basename(path), "engagement_session_latency_cloud.png"),
            isTRUE(file.size(path) > 0), identical(tools::md5sum(paired_path), paired_hash))
  invisible(NULL)
}

# Input: completed synthetic cohort directory. Verifies the batch CLI creates
# the eight selection PNGs while preserving the existing figures. Returns NULL.
test_engagement_session_cloud_batch <- function(cohort_dir) {
  original <- file.path(cohort_dir, c("engagement_mouse_differences.png", "engagement_cohort_overview.png",
                                      "engagement_session_latency_cloud.png"))
  original_hashes <- tools::md5sum(original)
  arguments <- c("--vanilla", "src/Rcode/plot_context_switch_engagement.R",
                 "--run-dir", cohort_dir, "--session-clouds")
  output <- system2(file.path(R.home("bin"), "Rscript"), shQuote(arguments), stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(output, "status"))) stop(paste(output, collapse = "\n"), call. = FALSE)
  selections <- c("first_choice", "first_correct", "after_first_correct", "after_reward", "after_omission",
                  "after_incorrect", "side_switch", "side_repeat")
  files <- list.files(cohort_dir, pattern = "^engagement_session_latency_cloud_.+\\.png$")
  stopifnot(identical(sort(files), sort(paste0("engagement_session_latency_cloud_", selections, ".png"))),
            all(file.size(file.path(cohort_dir, files)) > 0),
            identical(tools::md5sum(original), original_hashes))
  invisible(NULL)
}

if (sys.nframe() == 0L) {
  runner <- new.env(parent = globalenv())
  source("src/Rcode/tests/test_context_switch_engagement_runner.R", local = runner)
  implementation <- c("src/Rcode/run_context_switch_engagement.R",
                      "src/Rcode/run_context_switch_engagement_batch.R")
  if (any(!file.exists(implementation))) stop("Missing engagement runner implementation.", call. = FALSE)
  runner_module <- new.env(parent = globalenv())
  source(implementation[2L], local = runner_module)

  report_path <- "src/Rcode/plot_context_switch_engagement.R"
  if (!file.exists(report_path)) stop("Missing engagement report implementation.", call. = FALSE)
  report <- new.env(parent = globalenv())
  source(report_path, local = report)
  if (!is.function(report$context_switch_engagement_report_data) ||
      !is.function(report$plot_context_switch_engagement)) {
    stop("Missing engagement report interface.", call. = FALSE)
  }
  test_engagement_overview_plot(report)

  scratch <- tempfile("context_switch_engagement_report_", tmpdir = "data")
  stopifnot(dir.create(scratch))
  tryCatch({
    scratch <- normalizePath(scratch)
    fixture <- runner$make_engagement_runner_fixture(runner_module, scratch)
    runs <- run_engagement_report_fixture(runner, runner_module, fixture, file.path(scratch, "runs"))
    test_engagement_report_data(report, runs$pilot, runs$cohort)
    test_engagement_report_rendering(report, runs$pilot, runs$cohort)
    test_engagement_session_cloud(report, runs$cohort)
    test_engagement_session_cloud_batch(runs$cohort)
  }, finally = unlink(scratch, recursive = TRUE))
  cat("All engagement report tests passed.\n")
}
