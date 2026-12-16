# Synthetic saved-table tests for the held-out report. No model fitting is used.

# Input: file path. Returns its SHA-256 digest as a character scalar.
report_fixture_hash <- function(path) {
  substr(system2("sha256sum", shQuote(path), stdout = TRUE)[1L], 1L, 64L)
}

# Inputs: writable root, aggregation module and pilot flag. Returns the saved
# run directory. Counts are blocks, probabilities proportions, effects pp.
make_heldout_report_fixture <- function(root, module, pilot = FALSE) {
  dir.create(root, recursive = TRUE)
  roster <- data.frame(mouse = rep(c("CT990", "CT991"), each = 2L),
                       session = c("CT990_a", "CT990_b", "CT991_a", "CT991_b"))
  if (pilot) roster <- roster[1L, , drop = FALSE]
  labels <- transform(roster, rule_id = "fitted_primary", rule_version = "1",
                      label = rep(c("criterion-met", "criterion-unmet"), length.out = nrow(roster)))
  grid <- module$heldout_count_grid()
  counts <- merge(roster, grid, by = NULL)
  counts$blocks <- 10L
  counts$successes <- ifelse(counts$position == 0L, 10L,
                             ifelse(grepl("_a$", counts$session), 6L, 4L))
  # Choice four has no support for one mouse, but retention is still zero.
  sparse <- counts$position == 4L & (counts$mouse == "CT991" | counts$outcome == "post_first_correct_accuracy")
  counts$blocks[sparse] <- counts$successes[sparse] <- 0L
  reference <- module$summarize_heldout_reference(list(counts = counts, labels = labels), roster,
    list(id = "fitted_primary", version = "1"), FALSE)

  plan <- data.frame(design = rep(c("five_fold", "ten_fold", "chronological"), c(5L, 10L, 1L)),
                     fold = c(1:5, 1:10, 1L))
  split_labels <- merge(roster, plan, by = NULL)
  split_labels$rule_id <- "fitted_primary"
  split_labels$rule_version <- "1"
  split_labels$label <- labels$label[match(split_labels$session, labels$session)]
  split_labels$fit_status <- "ok"
  split_labels$B <- ifelse(split_labels$label == "criterion-met", 0.1, 0.8)
  split_labels$A <- 3
  split_labels$residual_iqr <- 2
  split_labels$n_original <- 24L
  split_labels$n_shared <- 18L
  split_labels$n_heldout <- 6L
  split_labels$n_fit <- 16L
  portions <- data.frame(portion = c("shared", "heldout"))
  split_counts <- merge(merge(counts, plan, by = NULL), portions, by = NULL)
  # Three complete folds have zero differences; two have 20 pp at choices
  # 1-3 and no choice 4. Position means are 8, 8, 8, 0; the average is 0.
  rows <- split_counts$mouse == "CT990" & split_counts$design == "five_fold" &
    split_counts$portion == "heldout" & split_counts$outcome == "switch_persistence"
  split_counts$successes[rows & split_counts$fold <= 3L] <- 5L
  missing <- rows & split_counts$fold > 3L & split_counts$position == 4L
  split_counts$blocks[missing] <- split_counts$successes[missing] <- 0L
  split <- module$summarize_heldout_choices(split_counts, split_labels, roster)
  index <- roster
  index$result_path <- file.path(root, paste0(roster$session, ".rds"))
  index$result_sha256 <- character(nrow(roster))
  for (i in seq_len(nrow(roster))) {
    session <- roster$session[i]
    assignments <- merge(data.frame(block_ix = 1:24), plan, by = NULL)
    assignments$mouse <- roster$mouse[i]
    assignments$session <- session
    assignments$row_id <- paste(session, assignments$block_ix, sep = "::")
    assignments$portion <- ifelse(assignments$block_ix %% 4L == 0L, "heldout", "shared")
    assignments$fit_eligible <- assignments$portion == "shared" & assignments$block_ix != 1L
    inner <- assignments[assignments$fit_eligible, c("mouse", "session", "design", "fold", "row_id", "block_ix")]
    inner$fold_id <- rep(1:10, length.out = nrow(inner))
    result <- list(blocks = data.frame(block_ix = 1:24, nrew = 1:24, tts = 1:24, side = rep(c("left", "right"), 12)),
                   block_evidence = data.frame(block_ix = 1:24, in_frozen_audit = TRUE),
                   assignments = assignments,
                   choice_counts = split_counts[split_counts$session == session, ],
                   split_labels = split_labels[split_labels$session == session, ],
                   inner_folds = inner,
                   meta = list(scope = list(type = "session", session = session)))
    saveRDS(result, index$result_path[i])
    index$result_sha256[i] <- report_fixture_hash(index$result_path[i])
  }
  tables <- list(reference = reference, split = split, split_labels = split_labels,
                 session_index = index, choice_counts = split_counts)
  saveRDS(tables, file.path(root, "tables.rds"))
  saveRDS(list(scope = list(type = if (pilot) "session" else "cohort", sessions = roster),
               rule_id = "fitted_primary", rule_version = "1"), file.path(root, "metadata.rds"))
  files <- c("tables.rds", "metadata.rds")
  hashes <- stats::setNames(vapply(file.path(root, files), report_fixture_hash, character(1)), files)
  saveRDS(list(output_sha256 = hashes), file.path(root, "complete.rds"))
  root
}

# Inputs: two numeric vectors. Checks equality allowing missing values.
expect_report_values <- function(actual, expected) {
  stopifnot(isTRUE(all.equal(actual, expected, tolerance = 1e-10, check.attributes = FALSE)))
}

# Inputs: saved cohort run and plotter function. Checks saved plot data, image
# files and independent rendering. Returns the first report directory.
check_heldout_cohort_report <- function(run, plotter) {
  inputs <- list.files(run, full.names = TRUE)
  hashes <- vapply(inputs, report_fixture_hash, character(1))
  first <- plotter(run)
  stopifnot(dir.exists(first), startsWith(normalizePath(first), normalizePath(run)))
  files <- c("behavioral_curves.png", "effect_estimates.png", "mouse_comparison_CT990.png",
             "mouse_comparison_CT991.png", "behavioral_curves_source.csv", "effect_estimates_source.csv",
             "mouse_comparison_CT990_source.csv", "mouse_comparison_CT991_source.csv", "split_comparison.csv")
  stopifnot(all(file.exists(file.path(first, files))))
  for (file in files[grepl("[.]png$", files)]) {
    stopifnot(identical(readBin(file.path(first, file), "raw", n = 8L),
                        as.raw(c(137, 80, 78, 71, 13, 10, 26, 10))))
  }
  curves <- utils::read.csv(file.path(first, "behavioral_curves_source.csv"))
  stopifnot(all(c("design", "portion", "label", "outcome", "position", "measure", "mean", "sd", "n_mice") %in% names(curves)))
  anchor <- curves[curves$outcome == "post_first_correct_accuracy" & curves$position == 0L, ]
  retention <- curves[curves$measure == "retention" & curves$position == 4L & curves$n_mice > 0L, ]
  stopifnot(nrow(anchor) > 0L, nrow(retention) > 0L, all(is.na(curves$sd[curves$n_mice < 2L])))
  expect_report_values(anchor$mean, rep(1, nrow(anchor)))
  stopifnot(any(retention$mean < 1))
  effects <- utils::read.csv(file.path(first, "effect_estimates_source.csv"))
  stopifnot(all(c("contrast", "mean_pp", "ci_lower_pp", "ci_upper_pp", "n_paired") %in% names(effects)),
            all(c(paste0("choice_", 1:4), "average") %in% effects$contrast), any(effects$n_paired == 0L))
  mouse <- utils::read.csv(file.path(first, "mouse_comparison_CT990_source.csv"))
  avg <- mouse[mouse$outcome == "switch_persistence" & mouse$measure == "choice_probability" & mouse$contrast == "average", ]
  stopifnot(nrow(avg) == 1L)
  expect_report_values(avg$difference_pp, 0)
  positions <- mouse[mouse$outcome == "switch_persistence" & mouse$measure == "choice_probability" &
                       mouse$contrast %in% paste0("choice_", 1:4), ]
  expect_report_values(sort(positions$difference_pp), c(0, 8, 8, 8))
  expect_report_values(mean(positions$difference_pp), 6)
  comparison <- utils::read.csv(file.path(first, "split_comparison.csv"))
  stopifnot(all(c("five_fold", "ten_fold", "chronological") %in% comparison$design),
            all(c("mean_pp", "ci_lower_pp", "ci_upper_pp", "p_t_raw") %in% names(comparison)))
  captions <- paste(readLines(file.path(first, "captions.md")), collapse = " ")
  stopifnot(all(vapply(c("Previous-side choice after a switch", "Blocks still contributing",
                         "Accuracy after the first correct choice", "Holm", "sample SD", "95%"),
                       function(term) grepl(term, captions, fixed = TRUE), logical(1))))
  saved <- vapply(file.path(first, files), report_fixture_hash, character(1))
  second <- plotter(run)
  stopifnot(first != second, dir.exists(second), identical(hashes, vapply(inputs, report_fixture_hash, character(1))),
            identical(saved, vapply(file.path(first, files), report_fixture_hash, character(1))))
  first
}

# Inputs: saved pilot run and plotter. Checks the split diagnostic and integrity
# checks without generating any pooled inference figure. Returns NULL.
check_heldout_pilot_report <- function(run, plotter) {
  report <- plotter(run)
  files <- c("pilot_split_counts.png", "pilot_split_counts_source.csv", "pilot_split_labels_source.csv")
  stopifnot(all(file.exists(file.path(report, files))),
            !file.exists(file.path(report, "effect_estimates.png")), !file.exists(file.path(report, "behavioral_curves.png")))
  counts <- utils::read.csv(file.path(report, "pilot_split_counts_source.csv"))
  labels <- utils::read.csv(file.path(report, "pilot_split_labels_source.csv"))
  stopifnot(all(c("design", "fold", "portion", "outcome", "position", "blocks") %in% names(counts)),
            any(counts$position == 4L), all(c("design", "fold", "label", "fit_status") %in% names(labels)),
            nrow(labels) == 16L)
  index <- readRDS(file.path(run, "tables.rds"))$session_index
  cat("tampered", file = index$result_path[1L], append = TRUE)
  failure <- tryCatch(plotter(run), error = identity)
  stopifnot(inherits(failure, "error"), grepl("hash|sha|integrity|digest", conditionMessage(failure), ignore.case = TRUE))
}

# Inputs: none. Runs the report tests on isolated synthetic saved tables.
test_context_switch_heldout_report <- function() {
  scratch <- tempfile("heldout-report-", tmpdir = "data")
  dir.create(scratch, recursive = TRUE)
  on.exit(unlink(scratch, recursive = TRUE))
  module <- new.env(parent = globalenv())
  source("src/Rcode/context_switch_heldout_summaries.R", local = module)
  source("src/Rcode/context_switch_heldout_io.R", local = module)
  plot_env <- new.env(parent = globalenv())
  source("src/Rcode/plot_context_switch_heldout.R", local = plot_env)
  cohort <- make_heldout_report_fixture(file.path(scratch, "cohort"), module)
  pilot <- make_heldout_report_fixture(file.path(scratch, "pilot"), module, TRUE)
  split <- readRDS(file.path(cohort, "tables.rds"))$split
  mouse <- plot_env$heldout_mouse_plot_data(split, "CT990")
  plot <- plot_env$heldout_mouse_difference_plot(mouse$differences)
  layers <- ggplot2::ggplot_build(plot)$data
  support <- Filter(function(layer) "label" %in% names(layer), layers)
  stopifnot(length(support) == 1L, nrow(support[[1L]]) == 10L,
            all(support[[1L]]$y == Inf), any(support[[1L]]$label == "3/5"))
  check_heldout_cohort_report(cohort, plot_env$plot_context_switch_heldout)
  check_heldout_pilot_report(pilot, plot_env$plot_context_switch_heldout)
}

if (sys.nframe() == 0L) test_context_switch_heldout_report()
