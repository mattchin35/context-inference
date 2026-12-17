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
