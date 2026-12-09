# Acceptance tests for criterion cohort validation, session runs, and provenance.

# Return the absolute src/Rcode directory as a character scalar.
get_criterion_runner_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  dirname(dirname(normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)))
}

# Build four original sessions with 36, 5, 4 and 0 eligible block rows respectively.
# Args: prepare function accepting a raw block table as in prepare_tts_blocks().
# Returns list(blocks, audit, sessions, folds). TTS is choices, nrew previous
# rewarded trials, and block/fold indices dimensionless. Block order is saved
# intentionally separate from the shuffled fold-file order.
make_criterion_runner_fixture <- function(prepare) {
  counts <- c(36L, 5L, 4L, 0L)
  sessions <- data.frame(mouse = c("mouse_a", "mouse_a", "mouse_b", "mouse_b"),
                         session = c("a_dense", "a_five", "b_sparse", "b_empty"))
  raw <- vector("list", length(counts))
  for (index in seq_along(counts)) {
    block <- seq_len(counts[index] + 2L)
    left <- block %% 2L == 0L
    rewards <- (block + block %/% 3L) %% 7L
    response <- 7 + (1 + left) * rewards + 3 * left + (block %% 3L)
    response[length(response)] <- NA_real_
    raw[[index]] <- data.frame(mouse = sessions$mouse[index], session = sessions$session[index],
                               block_ix = 2L * (block - 1L),
                               block_type = ifelse(left, "left_uncued", "right_uncued"),
                               trials_to_correct = response, prev_n_rewarded = c(NA_real_, rewards[-length(rewards)]))
  }
  cohort <- prepare(do.call(rbind, raw))
  folds <- cohort$blocks[cohort$blocks$session %in% sessions$session[1:2], c("mouse", "session", "row_id")]
  folds$fold_id <- rep(1:3, length.out = nrow(folds))
  cohort$sessions <- sessions
  cohort$folds <- folds
  cohort
}

# Write the synthetic frozen tables and separate dummy processed source paths.
# Args: root character(1) scratch path, fixture from make_criterion_runner_fixture(),
#   name character(1) cohort subdirectory. Returns list(directory, fixture), with
#   fixture roster's input_csv populated. Numerical source files are synthetic.
write_criterion_runner_fixture <- function(root, fixture, name = "frozen_cohort") {
  directory <- file.path(root, name)
  stopifnot(dir.create(directory))
  fixture$sessions$input_csv <- character(nrow(fixture$sessions))
  for (index in seq_len(nrow(fixture$sessions))) {
    processed <- file.path(root, paste0(name, "_", fixture$sessions$session[index]), "processed")
    stopifnot(dir.create(processed, recursive = TRUE))
    path <- file.path(processed, "block performance.csv")
    writeLines("synthetic live source content outside the frozen snapshot", path)
    fixture$sessions$input_csv[index] <- normalizePath(path, mustWork = TRUE)
  }
  utils::write.csv(fixture$blocks, file.path(directory, "blocks.csv"), row.names = FALSE)
  utils::write.csv(fixture$audit, file.path(directory, "audit.csv"), row.names = FALSE)
  utils::write.csv(fixture$sessions, file.path(directory, "session_paths.csv"), row.names = FALSE)
  utils::write.csv(fixture$folds[rev(seq_len(nrow(fixture$folds))), ],
                   file.path(directory, "cv_folds.csv"), row.names = FALSE)
  list(directory = directory, fixture = fixture)
}

# Verify the independently generated block and fold counts before the RED gate.
# Args: fixture list above. Returns invisible NULL. Counts are eligible blocks.
test_criterion_runner_fixture <- function(fixture) {
  counts <- table(factor(fixture$blocks$session, levels = fixture$sessions$session))
  stopifnot(identical(as.integer(counts), c(36L, 5L, 4L, 0L)),
            identical(fixture$blocks$row_id, fixture$audit$row_id[fixture$audit$included]),
            nrow(fixture$folds) == 41L, all(table(fixture$folds$session, fixture$folds$fold_id) > 0))
  invisible(NULL)
}

# Check an expression raises an error containing a relevant field or condition.
# Args: unevaluated expression and character(1) regex. Returns invisible NULL.
expect_criterion_runner_error <- function(expression, pattern) {
  failure <- tryCatch(eval(substitute(expression), parent.frame()), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Verify dry-run paths, CLI entry points, and ordered joins to the saved folds.
# Args: runner sourced environment, input list from write_criterion_runner_fixture(),
#   scratch and rcode_root character filesystem paths. Returns invisible NULL.
test_criterion_runner_dry_runs <- function(runner, input, scratch, rcode_root) {
  original_fit <- runner$fit_criterion_session
  on.exit(runner$fit_criterion_session <- original_fit)
  runner$fit_criterion_session <- function(...) stop("dry run attempted a session fit")
  output <- file.path(scratch, "dry output")
  single <- runner$run_tts_criterion(input$directory, "a_dense", output, dry_run = TRUE)
  batch <- runner$run_tts_criterion_batch(input$directory, output, workers = 2L, dry_run = TRUE)
  expected <- input$fixture$blocks
  ordered_folds <- input$fixture$folds$fold_id[match(expected$row_id, input$fixture$folds$row_id)]
  stopifnot(!file.exists(output), identical(batch$cohort$blocks$row_id, expected$row_id),
            identical(as.integer(batch$cohort$blocks$fold_id), ordered_folds),
            identical(single$cohort$blocks$row_id, expected$row_id[expected$session == "a_dense"]),
            identical(as.integer(single$cohort$blocks$fold_id), ordered_folds[expected$session == "a_dense"]))
  dense <- single$support[single$support$session == "a_dense", ]
  stopifnot(nrow(single$support) == 1L, nrow(batch$support) == 4L, dense$n_eligible == 36L,
            dense$n_invalid_tts == 1L, dense$last_block_ix == 74L,
            max(single$cohort$blocks$block_ix) == 72L,
            all(!file.exists(file.path(dirname(input$fixture$sessions$input_csv), "tts_criterion"))))

  for (script in c("run_tts_criterion.R", "run_tts_criterion_batch.R")) {
    extra <- if (script == "run_tts_criterion.R") c("--session-id", "a_dense") else c("--workers", "2")
    arguments <- c(file.path(rcode_root, script), "--cohort-dir", input$directory,
                   "--output-root", output, "--dry-run", extra)
    cli <- system2(file.path(R.home("bin"), "Rscript"), shQuote(arguments), stdout = TRUE, stderr = TRUE)
    stopifnot(is.null(attr(cli, "status")), length(cli) > 0L, !file.exists(output))
  }
  invisible(NULL)
}

# Exercise fold key, owner, coverage and label failures before dispatch.
# Args: runner environment, input list with owned frozen tables, scratch path.
# Returns invisible NULL; original fixture folds are restored on exit.
test_criterion_runner_bad_folds <- function(runner, input, scratch) {
  path <- file.path(input$directory, "cv_folds.csv")
  folds <- utils::read.csv(path, stringsAsFactors = FALSE)
  on.exit(utils::write.csv(folds, path, row.names = FALSE))
  output <- file.path(scratch, "invalid_run")
  five <- which(folds$session == "a_five")[1L]
  utils::write.csv(folds[-five, ], path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion_batch(input$directory, output, dry_run = TRUE),
                                "fold|missing|coverage")
  utils::write.csv(rbind(folds, folds[1L, ]), path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion(input$directory, "a_dense", output, dry_run = TRUE),
                                "duplicate|unique|key")
  bad <- folds
  bad$row_id[1L] <- "unknown_block"
  utils::write.csv(bad, path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion_batch(input$directory, output, dry_run = TRUE),
                                "unknown|extra|key|row_id")
  bad <- folds
  bad$mouse[1L] <- "other_mouse"
  utils::write.csv(bad, path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion_batch(input$directory, output, dry_run = TRUE),
                                "owner|mouse|key")
  bad <- folds
  bad$fold_id[bad$session == "a_five" & bad$fold_id == 3L] <- 4L
  utils::write.csv(bad, path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion_batch(input$directory, output, dry_run = TRUE),
                                "consecutive|fold")
  sparse_id <- input$fixture$blocks[input$fixture$blocks$session == "b_sparse", c("mouse", "session", "row_id")][1L, ]
  sparse_id$fold_id <- 1L
  utils::write.csv(rbind(folds, sparse_id), path, row.names = FALSE)
  expect_criterion_runner_error(runner$run_tts_criterion_batch(input$directory, output, dry_run = TRUE),
                                "extra|expected|sparse|fold")
  stopifnot(!file.exists(output))
  invisible(NULL)
}

# Read and validate a completed review run and its session result table.
# Args: directory absolute run path, sessions character vector of full IDs.
# Returns list(features, paired, support, results) of saved data.frames.
read_criterion_test_run <- function(directory, sessions) {
  files <- c("features.csv", "paired_features.csv", "session_support.csv", "session_results.csv",
             "metadata.rds", "complete.rds")
  stopifnot(identical(directory, normalizePath(directory, mustWork = TRUE)),
            all(file.exists(file.path(directory, files))))
  features <- utils::read.csv(file.path(directory, "features.csv"), stringsAsFactors = FALSE)
  paired <- utils::read.csv(file.path(directory, "paired_features.csv"), stringsAsFactors = FALSE)
  support <- utils::read.csv(file.path(directory, "session_support.csv"), stringsAsFactors = FALSE)
  results <- utils::read.csv(file.path(directory, "session_results.csv"), stringsAsFactors = FALSE)
  stopifnot(nrow(features) == 4L * length(sessions), nrow(paired) == 2L * length(sessions),
            setequal(features$session, sessions), setequal(paired$session, sessions),
            setequal(support$session, sessions), setequal(results$session, sessions),
            nrow(results) == length(sessions), all(file.exists(results$result_path)),
            !anyDuplicated(features[, c("mouse", "session", "model_formula", "lambda_choice")]),
            !anyDuplicated(paired[, c("mouse", "session", "lambda_choice")]))
  list(features = features, paired = paired, support = support, results = results)
}

# Fit synthetic single/batch runs and verify cache behavior and archival reruns.
# Args: runner environment, input list and scratch path. Returns invisible NULL.
test_criterion_runner_completed_runs <- function(runner, input, scratch) {
  cohort <- input$directory
  output <- file.path(scratch, "single_review")
  first <- runner$run_tts_criterion(cohort, "a_dense", output)
  single <- read_criterion_test_run(first, "a_dense")
  batch_dir <- runner$run_tts_criterion_batch(cohort, file.path(scratch, "batch_review"), workers = 2L)
  batch <- read_criterion_test_run(batch_dir, input$fixture$sessions$session)
  dense_features <- batch$features[batch$features$session == "a_dense", ]
  dense_features <- dense_features[match(paste(single$features$model_formula, single$features$lambda_choice),
                                        paste(dense_features$model_formula, dense_features$lambda_choice)), ]
  metrics <- c("model_formula", "lambda_choice", "lambda_value", "average_reward_slope",
               "average_intercept", "residual_sd", "status")
  stopifnot(all(single$features$status == "ok"),
            isTRUE(all.equal(single$features[metrics], dense_features[metrics], check.attributes = FALSE)),
            all(batch$features$status[batch$features$session %in% c("b_sparse", "b_empty")] == "insufficient_blocks"),
            all(is.na(batch$paired$delta_average_reward_slope[batch$paired$session %in% c("b_sparse", "b_empty")])))
  sparse <- readRDS(batch$results$result_path[batch$results$session == "b_sparse"])
  empty <- readRDS(batch$results$result_path[batch$results$session == "b_empty"])
  dense <- readRDS(single$results$result_path)
  work_parent <- file.path(dirname(input$fixture$sessions$input_csv[1L]), "tts_criterion")
  stopifnot(startsWith(single$results$result_path, paste0(work_parent, "/")),
            all(c("blocks", "features", "predictions", "meta") %in% names(dense)), is.list(dense$meta$cache_key),
            nrow(dense$blocks) == 36L, nrow(dense$predictions) == 144L,
            nrow(sparse$blocks) == 4L, all(is.na(sparse$blocks$fold_id)), nrow(sparse$predictions) == 0L,
            nrow(empty$blocks) == 0L, nrow(empty$features) == 4L)

  originals <- c(file.path(first, "features.csv"), single$results$result_path)
  hashes <- tools::md5sum(originals)
  writeLines("changed live CSV contents, intentionally invalid for any data reader", input$fixture$sessions$input_csv[1L])
  reused <- runner$run_tts_criterion(cohort, "a_dense", output)
  stopifnot(identical(first, reused), identical(tools::md5sum(originals), hashes))
  rerun <- runner$run_tts_criterion(cohort, "a_dense", output, rerun = TRUE)
  rerun_result <- read_criterion_test_run(rerun, "a_dense")$results$result_path
  stopifnot(!identical(first, rerun), !identical(rerun_result, single$results$result_path),
            identical(tools::md5sum(originals), hashes))

  fold_path <- file.path(cohort, "cv_folds.csv")
  folds <- utils::read.csv(fold_path)
  on.exit(utils::write.csv(folds, fold_path, row.names = FALSE))
  altered <- folds
  dense_rows <- which(altered$session == "a_dense")
  swapped <- c(dense_rows[which(altered$fold_id[dense_rows] == 1L)[1L]],
               dense_rows[which(altered$fold_id[dense_rows] == 2L)[1L]])
  altered$fold_id[swapped] <- rev(altered$fold_id[swapped])
  utils::write.csv(altered, fold_path, row.names = FALSE)
  changed <- runner$run_tts_criterion(cohort, "a_dense", output)
  changed_result <- read_criterion_test_run(changed, "a_dense")$results$result_path
  changed_saved <- readRDS(changed_result)
  stopifnot(!changed %in% c(first, rerun), !changed_result %in% c(single$results$result_path, rerun_result),
            !identical(changed_saved$meta$cache_key, dense$meta$cache_key),
            sum(changed_saved$blocks$fold_id != dense$blocks$fold_id) == 2L,
            identical(tools::md5sum(originals), hashes))
  invisible(NULL)
}

# Construct an independent historical comparison fixture in original units.
# Input: none. Returns list(features, reference), each 4 keyed interaction rows
# covering two penalties for one fitted and one unavailable session. The prior
# unavailable rows use the legacy textual missing marker rather than numeric NA.
make_criterion_history_fixture <- function() {
  estimates <- data.frame(lambda_value = c(0.02, 0.08, NA, NA),
                          coefficient_intercept = c(8, 9, NA, NA),
                          coefficient_prev_n_rewarded = c(0.3, 0.4, NA, NA),
                          coefficient_block_side_left = c(2, 1, NA, NA),
                          coefficient_prev_n_rewarded_block_side_left = c(0.2, 0.2 - 1e-9, NA, NA),
                          right_intercept = c(8, 9, NA, NA), left_intercept = c(10, 10, NA, NA),
                          average_intercept = c(9, 9.5, NA, NA), right_reward_slope = c(0.3, 0.4, NA, NA),
                          left_reward_slope = c(0.5, 0.6 - 1e-9, NA, NA),
                          average_reward_slope = c(0.4, 0.5 - 5e-10, NA, NA), residual_sd = c(0.9, 1.1, NA, NA))
  current <- cbind(data.frame(mouse = "mouse_a", session = rep(c("a_dense", "a_empty"), each = 2L),
                              model_formula = "rewards_x_side", model_type = "elastic_net", alpha = 0.5,
                              lambda_choice = rep(c("lambda.min", "lambda.1se"), 2L), n_valid_blocks = c(36L, 36L, 0L, 0L)),
                   estimates, status = c("ok", "ok", "insufficient_blocks", "insufficient_blocks"),
                   slope_pass = c(TRUE, TRUE, NA, NA))
  reference <- current[, setdiff(names(current), c("status", "slope_pass"))]
  reference[3:4, names(estimates)] <- "None"
  disregarded <- reference[1L, ]
  disregarded$model_type <- "lasso"
  disregarded$lambda_value <- "999"
  wrong_alpha <- reference[2L, ]
  wrong_alpha$alpha <- 0.75
  reference <- rbind(reference[4:1, ], disregarded, wrong_alpha)
  list(features = current, reference = reference)
}

# Check keyed historical tolerances, legacy missingness and strict slope status.
# Args: runner sourced environment. Returns invisible NULL. Tolerances use
# stored coefficient/outcome units, and max_abs_diff per field is unit-specific.
test_criterion_history_comparison <- function(runner) {
  fixture <- make_criterion_history_fixture()
  current <- fixture$features
  current$coefficient_intercept[1L] <- 8 + 3e-7
  exact <- runner$compare_tts_criterion_history(current, fixture$reference)
  stopifnot(isTRUE(exact$passed), is.data.frame(exact$discrepancies), nrow(exact$discrepancies) == 0L,
            is.data.frame(exact$max_discrepancies), all(c("field", "max_abs_diff") %in% names(exact$max_discrepancies)))
  maxima <- exact$max_discrepancies
  stopifnot(isTRUE(all.equal(maxima$max_abs_diff[maxima$field == "coefficient_intercept"], 3e-7, tolerance = 1e-7)))

  current$coefficient_intercept[1L] <- 8 + 2e-5
  current$average_reward_slope[2L] <- 0.5 + 5e-10
  current$slope_pass[2L] <- FALSE
  current$residual_sd[1L] <- NA_real_
  current$n_valid_blocks[2L] <- 35L
  failed <- runner$compare_tts_criterion_history(current, fixture$reference)
  rows <- failed$discrepancies
  stopifnot(identical(failed$passed, FALSE), all(c("mouse", "session", "model_formula", "lambda_choice", "field") %in% names(rows)),
            all(c("coefficient_intercept", "residual_sd", "n_valid_blocks", "slope_pass") %in% rows$field),
            !"average_reward_slope" %in% rows$field, all(rows$session == "a_dense"),
            all(rows$lambda_choice[rows$field == "slope_pass"] == "lambda.1se"))

  for (reference in list(fixture$reference[-1L, ], rbind(fixture$reference, fixture$reference[1L, ]))) {
    invalid <- tryCatch(runner$compare_tts_criterion_history(fixture$features, reference), error = identity)
    stopifnot(if (inherits(invalid, "error")) grepl("key|missing|duplicate|unique|match", conditionMessage(invalid),
                                                   ignore.case = TRUE) else identical(invalid$passed, FALSE))
  }
  invisible(NULL)
}

# Confirm a different snapshot under the historical name fails before fitting.
# Args: runner environment, fixture list, scratch path. Returns invisible NULL.
test_criterion_runner_pins <- function(runner, fixture, scratch) {
  input <- write_criterion_runner_fixture(scratch, fixture, "sac_tts_2026-11-08_195003_cohort")
  reference <- make_criterion_history_fixture()$reference
  utils::write.csv(reference, file.path(input$directory, "parameters.csv"), row.names = FALSE)
  output <- file.path(scratch, "failed_historical")
  expect_criterion_runner_error(runner$run_tts_criterion(input$directory, "a_dense", output, dry_run = TRUE),
                                "SHA-256|checksum|hash|pin")
  stopifnot(!file.exists(output))
  invisible(NULL)
}

# Run only synthetic I/O under the ignored repository data directory.
# Args: runner environment, fixture list, rcode_root path. Returns invisible NULL.
test_criterion_runner <- function(runner, fixture, rcode_root) {
  data_dir <- file.path(dirname(dirname(rcode_root)), "data")
  if (!dir.exists(data_dir)) stopifnot(dir.create(data_dir))
  scratch <- tempfile("test_criterion_runner_", tmpdir = data_dir)
  stopifnot(dir.create(scratch))
  on.exit(unlink(scratch, recursive = TRUE))
  input <- write_criterion_runner_fixture(scratch, fixture)
  test_criterion_runner_dry_runs(runner, input, scratch, rcode_root)
  test_criterion_runner_bad_folds(runner, input, scratch)
  test_criterion_runner_completed_runs(runner, input, scratch)
  test_criterion_history_comparison(runner)
  test_criterion_runner_pins(runner, fixture, scratch)
  invisible(NULL)
}

rcode_root <- get_criterion_runner_test_root()
fixture_environment <- new.env(parent = globalenv())
source(file.path(rcode_root, "tts_data.R"), local = fixture_environment)
fixture <- make_criterion_runner_fixture(fixture_environment$prepare_tts_blocks)
test_criterion_runner_fixture(fixture)
runner <- new.env(parent = globalenv())
for (script in c("run_tts_criterion.R", "run_tts_criterion_batch.R")) {
  path <- file.path(rcode_root, script)
  if (file.exists(path)) source(path, local = runner)
}
required <- c("run_tts_criterion", "run_tts_criterion_batch", "compare_tts_criterion_history")
missing <- required[!vapply(required, exists, logical(1), envir = runner, mode = "function", inherits = FALSE)]
if (length(missing)) stop("Missing TTS criterion runner functions: ", paste(missing, collapse = ", "), call. = FALSE)

test_criterion_runner(runner, fixture, rcode_root)
cat("All TTS criterion runner and historical comparison tests passed.\n")
