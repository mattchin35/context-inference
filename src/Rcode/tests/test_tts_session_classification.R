# Acceptance tests for the primary TTS session rule and scoped saved runs.

# Return the absolute src/Rcode directory as a character scalar.
get_classification_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  dirname(dirname(normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)))
}

# Build a keyed synthetic criterion RDS and an audit support row.
# Args: mouse/session character scalars, B in choices per previous rewarded
# trial, A and iqr in choices, status character(1), n integer eligible blocks.
# Returns list(result, support). Missing saved features may coexist with valid
# blockwise evidence; a skipped fit emits no selected predictions.
make_classification_fixture <- function(mouse = "A", session = "A_2026-01-02_090000", B = 0.25,
                                        A = 4, iqr = 3, status = "ok", n = 6L) {
  index <- seq_len(n)
  side <- rep(c("right", "left"), length.out = n)
  rewards <- rep(c(0, 1, 2, 3, 4, 5), length.out = n)
  fitted <- (if (is.finite(A)) A else 4) + (if (is.finite(B)) B else 0.25) * rewards
  residual <- rep(c(-1, -1, -1, 1, 1, 1), length.out = n) * (if (is.finite(iqr)) iqr / 2 else 1.5)
  blocks <- data.frame(row_id = if (n) paste(mouse, session, 2L * index, sep = "::") else character(),
                       mouse = rep(mouse, n), session = rep(session, n), block_ix = 2L * index,
                       tts = fitted + residual, nrew = rewards, side = factor(side, levels = c("right", "left")),
                       fold_id = if (n < 5L) rep(NA_integer_, n) else rep(1:3, length.out = n))
  reason <- if (status == "ok") "" else "Fewer than five eligible blocks."
  selected <- data.frame(mouse = mouse, session = session, model_formula = "rewards_plus_side",
                         model_type = "elastic_net", alpha = 0.5, lambda_choice = "lambda.min", n_valid_blocks = n,
                         lambda_value = if (status == "ok") 0.2 else NA_real_,
                         coefficient_intercept = A, coefficient_prev_n_rewarded = B,
                         coefficient_block_side_left = if (status == "ok") 0 else NA_real_,
                         coefficient_prev_n_rewarded_block_side_left = if (status == "ok") 0 else NA_real_,
                         right_reward_slope = B, left_reward_slope = B, average_reward_slope = B,
                         right_intercept = A, left_intercept = A, average_intercept = A,
                         residual_iqr = iqr, residual_sd = if (n > 1L && status == "ok") stats::sd(residual) else NA_real_,
                         residual_mad_raw = if (n && status == "ok") stats::mad(residual, constant = 1) else NA_real_,
                         status = status, reason = reason, warnings = "synthetic warning",
                         right_n_blocks = sum(side == "right"), left_n_blocks = sum(side == "left"),
                         right_n_distinct_nrew = length(unique(rewards[side == "right"])),
                         left_n_distinct_nrew = length(unique(rewards[side == "left"])),
                         right_min_nrew = if (n) 0 else NA_real_, right_max_nrew = if (n) max(rewards[side == "right"]) else NA_real_,
                         left_min_nrew = if (n >= 2L) 1 else NA_real_, left_max_nrew = if (n >= 2L) max(rewards[side == "left"]) else NA_real_,
                         right_n_zero = as.integer(n > 0L), left_n_zero = 0L,
                         right_intercept_extrapolated = if (n) FALSE else NA,
                         left_intercept_extrapolated = if (n >= 2L) TRUE else NA)
  other <- selected
  other$lambda_choice <- "lambda.1se"
  other$average_intercept <- 99
  interaction <- selected
  interaction$model_formula <- "rewards_x_side"
  interaction$average_reward_slope <- 9
  interaction_1se <- interaction
  interaction_1se$lambda_choice <- "lambda.1se"
  predictions <- blocks
  predictions$predicted_tts <- fitted
  predictions$residual <- residual
  predictions$model_formula <- rep(selected$model_formula, n)
  predictions$lambda_choice <- rep(selected$lambda_choice, n)
  if (status != "ok") predictions <- predictions[FALSE, , drop = FALSE]
  support <- data.frame(mouse = mouse, session = session, n_eligible = n, n_original = n + 2L,
                        n_excluded = 2L, n_invalid_tts = 1L, last_block_ix = 2L * (n + 1L),
                        n_immediate_correct = sum(blocks$tts == 0), truncation = "unknown", task_contingencies = "unknown")
  list(result = list(blocks = blocks, features = rbind(other, interaction, selected, interaction_1se),
                     predictions = predictions, meta = list(cache_key = list(mouse = mouse, session = session))),
       support = support)
}

# Require an error mentioning the affected input. Args: unevaluated expression
# and character regex, no units. Returns invisible NULL.
expect_classification_error <- function(expression, pattern) {
  failure <- tryCatch(eval(substitute(expression), parent.frame()), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Check primary outcomes at simultaneous and individual numerical boundaries.
# Args: module sourced environment. Returns invisible NULL.
test_classification_thresholds <- function(module) {
  eps <- .Machine$double.eps
  cases <- expand.grid(slope_pass = c(FALSE, TRUE), intercept_pass = c(FALSE, TRUE), iqr_pass = c(FALSE, TRUE))
  for (index in seq_len(nrow(cases))) {
    expected <- cases[index, ]
    B <- if (expected$slope_pass) 0.5 - eps / 4 else 0.5
    A <- if (expected$intercept_pass) 4 else 4 + 4 * eps
    iqr <- if (expected$iqr_pass) 3 else 3 + 2 * eps
    fixture <- make_classification_fixture(B = B, A = A, iqr = iqr)
    row <- module$classify_tts_session(fixture$result, fixture$support)
    stopifnot(is.data.frame(row), nrow(row) == 1L, identical(row$mouse, fixture$support$mouse),
              identical(row$session, fixture$support$session), identical(row$rule_id, "fitted_primary"),
              identical(row$rule_version, "1"), identical(row$B, B), identical(row$A, A),
              identical(row$residual_iqr, iqr), identical(row$slope_pass, expected$slope_pass),
              identical(row$intercept_pass, expected$intercept_pass), identical(row$iqr_pass, expected$iqr_pass),
              identical(row$label, if (all(unlist(expected))) "criterion-met" else "criterion-unmet"))
  }
  for (slope in c(-0.5 - eps, -0.5, -0.5 + eps / 4, 0.5 + eps)) {
    fixture <- make_classification_fixture(B = slope)
    row <- module$classify_tts_session(fixture$result, fixture$support)
    stopifnot(identical(row$B, slope), identical(row$slope_pass, abs(slope) < 0.5))
  }
  stopifnot(row$n_eligible == 6L, row$n_invalid_tts == 1L, row$last_block_ix == 14L,
            isTRUE(row$left_intercept_extrapolated), identical(row$warnings, "synthetic warning"))
  invisible(NULL)
}

# Check partial evidence and errors in the saved criterion data contract.
# Args: module sourced environment. Returns invisible NULL.
test_classification_availability_and_keys <- function(module) {
  fixture <- make_classification_fixture(B = 0.5, iqr = NA_real_)
  row <- module$classify_tts_session(fixture$result, fixture$support)
  stopifnot(row$label == "unavailable", identical(row$slope_pass, FALSE), identical(row$intercept_pass, TRUE),
            identical(row$iqr_pass, NA), is.character(row$reason), !is.na(row$reason), nzchar(row$reason))
  fixture <- make_classification_fixture(B = NA_real_, A = NA_real_, iqr = NA_real_,
                                        status = "insufficient_blocks", n = 0L)
  row <- module$classify_tts_session(fixture$result, fixture$support)
  stopifnot(row$label == "unavailable", all(is.na(row[c("B", "A", "residual_iqr")])),
            all(is.na(row[c("slope_pass", "intercept_pass", "iqr_pass")])), row$n_eligible == 0L,
            grepl("Fewer than five eligible blocks", row$reason, fixed = TRUE))
  fixture <- make_classification_fixture()
  result <- fixture$result
  bad <- result
  bad$features <- rbind(result$features, result$features[3L, ])
  expect_classification_error(module$classify_tts_session(bad, fixture$support), "feature|duplicate|key")
  bad <- result
  bad$features <- result$features[-3L, ]
  expect_classification_error(module$classify_tts_session(bad, fixture$support), "feature|missing|key")
  bad <- result
  bad$blocks$row_id[2L] <- bad$blocks$row_id[1L]
  expect_classification_error(module$classify_tts_session(bad, fixture$support), "duplicate|block|row_id")
  bad <- result
  bad$predictions <- bad$predictions[-1L, ]
  expect_classification_error(module$classify_tts_session(bad, fixture$support), "prediction|coverage|block")
  bad <- result
  bad$predictions$row_id[1L] <- "entirely_foreign_block"
  expect_classification_error(module$classify_tts_session(bad, fixture$support), "prediction|key|row_id")
  support <- fixture$support
  support$mouse <- "foreign_mouse"
  expect_classification_error(module$classify_tts_session(result, support), "mouse|owner|key")
  support <- fixture$support
  support$n_eligible <- 7L
  expect_classification_error(module$classify_tts_session(result, support), "eligible|count|support")
  invisible(NULL)
}

# Write a synthetic completed criterion source with real output/result digests.
# Args: scratch character(1) path, sha256 Stage 1 hashing function. Returns
# list(directory, roster, marker, roster_sha256, pilot) using owned scratch files.
write_classification_source <- function(scratch, sha256) {
  directory <- file.path(scratch, "criterion source")
  stopifnot(dir.create(directory))
  pilot <- "A_2026-01-04_163000"
  fixtures <- list(make_classification_fixture(session = pilot, B = -0.5),
                   make_classification_fixture("B", "B_2026-01-10_123000"),
                   make_classification_fixture(session = "A_2026-01-01_133000", B = 0.5 - .Machine$double.eps / 4),
                   make_classification_fixture(session = "A_2026-01-01_090000", B = NA_real_, A = NA_real_,
                                               iqr = NA_real_, status = "insufficient_blocks", n = 0L))
  support <- do.call(rbind, lapply(fixtures, `[[`, "support"))
  roster <- support[, c("mouse", "session")]
  result_paths <- file.path(directory, paste0("session_", seq_along(fixtures), ".rds"))
  for (index in seq_along(fixtures)) saveRDS(fixtures[[index]]$result, result_paths[index])
  roster$result_path <- normalizePath(result_paths, mustWork = TRUE)
  utils::write.csv(roster, file.path(directory, "session_results.csv"), row.names = FALSE)
  utils::write.csv(support[rev(seq_len(nrow(support))), ], file.path(directory, "session_support.csv"), row.names = FALSE)
  features <- do.call(rbind, lapply(lapply(fixtures, `[[`, "result"), `[[`, "features"))
  utils::write.csv(features, file.path(directory, "features.csv"), row.names = FALSE)
  roster_sha <- paste(rep("a", 64L), collapse = "")
  cache_key <- list(fit_key = list(analysis_version = "tts_criterion_v1", input_sha256 = c("session_paths.csv" = roster_sha)),
                    sessions = roster$session)
  saveRDS(list(generator = "run_tts_criterion", cache_key = cache_key), file.path(directory, "metadata.rds"))
  outputs <- c("session_results.csv", "session_support.csv", "features.csv", "metadata.rds")
  marker <- list(cache_key = cache_key, output_sha256 = sha256(directory, outputs),
                 result_md5 = tools::md5sum(roster$result_path))
  saveRDS(marker, file.path(directory, "complete.rds"))
  list(directory = directory, roster = roster, marker = marker, roster_sha256 = roster_sha, pilot = pilot)
}

# Read validated classification outputs and check canonical vs published keys.
# Args: directory completed path, source list, sessions expected character IDs.
# Returns canonical labels data.frame, with original estimate precision.
read_classification_test_run <- function(directory, source, sessions) {
  files <- c("labels.rds", "labels.csv", "metadata.rds", "complete.rds")
  stopifnot(identical(directory, normalizePath(directory, mustWork = TRUE)), all(file.exists(file.path(directory, files))))
  canonical <- readRDS(file.path(directory, "labels.rds"))
  published <- utils::read.csv(file.path(directory, "labels.csv"), colClasses = c(rule_version = "character"))
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  cols <- c("mouse", "session", "rule_id", "rule_version", "label")
  stopifnot(is.data.frame(canonical), identical(canonical$session, sessions),
            identical(canonical[cols], published[cols]), all(canonical$rule_version == "1"),
            all(canonical$rule_id == "fitted_primary"), !anyDuplicated(canonical[c("mouse", "session", "rule_id")]),
            identical(metadata$source_run, normalizePath(source$directory, mustWork = TRUE)),
            identical(metadata$roster_sha256, source$roster_sha256), !is.null(metadata$scope))
  canonical
}

# Check full-roster order, scoped agreement, precision and versioned reuse.
# Args: runner environment, source list and scratch path. Returns invisible NULL.
test_classification_runner_scope <- function(runner, source, scratch) {
  output <- file.path(scratch, "classification output")
  single_plan <- runner$run_tts_session_classification(source$directory, source$pilot, output, dry_run = TRUE)
  batch_plan <- runner$run_tts_session_classification_batch(source$directory, output, workers = 2L, dry_run = TRUE)
  stopifnot(is.list(single_plan), is.list(batch_plan), !file.exists(output))
  pilot <- runner$run_tts_session_classification(source$directory, source$pilot, output)
  batch <- runner$run_tts_session_classification_batch(source$directory, output, workers = 2L)
  single <- read_classification_test_run(pilot, source, source$pilot)
  labels <- read_classification_test_run(batch, source, source$roster$session)
  selected <- labels[labels$session == source$pilot, , drop = FALSE]
  stopifnot(!identical(pilot, batch), isTRUE(all.equal(single, selected, check.attributes = FALSE)),
            all(labels$session_order == c(3L, 1L, 2L, 1L)),
            identical(labels$label, c("criterion-unmet", "criterion-met", "criterion-met", "unavailable")),
            identical(labels$B[3L], 0.5 - .Machine$double.eps / 4), isTRUE(labels$slope_pass[3L]))
  original <- file.path(pilot, c("labels.rds", "labels.csv", "complete.rds"))
  hashes <- tools::md5sum(original)
  same <- runner$run_tts_session_classification(source$directory, source$pilot, output)
  fresh <- runner$run_tts_session_classification(source$directory, source$pilot, output, rerun = TRUE)
  stopifnot(identical(same, pilot), !identical(fresh, pilot), identical(tools::md5sum(original), hashes))
  invisible(NULL)
}

# Check failed source checksum and keyed roster validations before writing.
# Args: runner, source from write_classification_source(), scratch path and
# sha256 hashing function. Returns invisible NULL.
test_classification_source_validation <- function(runner, source, scratch, sha256) {
  output <- file.path(scratch, "invalid output")
  support_path <- file.path(source$directory, "session_support.csv")
  completion <- file.path(source$directory, "complete.rds")
  support <- utils::read.csv(support_path, stringsAsFactors = FALSE)
  duplicate <- rbind(support, support[1L, ])
  utils::write.csv(duplicate, support_path, row.names = FALSE)
  expect_classification_error(runner$run_tts_session_classification_batch(source$directory, output, dry_run = TRUE),
                              "digest|checksum|SHA-256|hash|identity")
  updated <- source$marker
  updated$output_sha256 <- sha256(source$directory, names(updated$output_sha256))
  saveRDS(updated, completion)
  expect_classification_error(runner$run_tts_session_classification_batch(source$directory, output, dry_run = TRUE),
                              "duplicate|unique|roster|key")
  utils::write.csv(support[-1L, ], support_path, row.names = FALSE)
  updated$output_sha256 <- sha256(source$directory, names(updated$output_sha256))
  saveRDS(updated, completion)
  expect_classification_error(runner$run_tts_session_classification(source$directory, source$pilot, output, dry_run = TRUE),
                              "missing|roster|key|support")
  utils::write.csv(support, support_path, row.names = FALSE)
  updated$output_sha256 <- sha256(source$directory, names(updated$output_sha256))
  saveRDS(updated, completion)
  changed <- readRDS(source$roster$result_path[1L])
  changed$meta$altered <- TRUE
  saveRDS(changed, source$roster$result_path[1L])
  expect_classification_error(runner$run_tts_session_classification(source$directory, source$pilot, output, dry_run = TRUE),
                              "digest|checksum|MD5|hash|identity")
  stopifnot(!file.exists(output))
  invisible(NULL)
}

# Run synthetic I/O in a disposable directory under ignored project data/.
# Args: runner environment, rcode_root path, sha256 function. Returns NULL.
test_classification_runners <- function(runner, rcode_root, sha256) {
  data_dir <- file.path(dirname(dirname(rcode_root)), "data")
  if (!dir.exists(data_dir)) stopifnot(dir.create(data_dir))
  scratch <- tempfile("test_classification_", tmpdir = data_dir)
  stopifnot(dir.create(scratch))
  on.exit(unlink(scratch, recursive = TRUE))
  source <- write_classification_source(scratch, sha256)
  test_classification_runner_scope(runner, source, scratch)
  test_classification_source_validation(runner, source, scratch, sha256)
  invisible(NULL)
}

rcode_root <- get_classification_test_root()
fixture <- make_classification_fixture()
stopifnot(nrow(fixture$result$blocks) == 6L, stats::IQR(fixture$result$predictions$residual) == 3,
          identical(fixture$result$blocks$row_id, fixture$result$predictions$row_id))
module <- new.env(parent = globalenv())
for (file in c("tts_session_classification.R", "run_tts_session_classification.R", "run_tts_session_classification_batch.R")) {
  implementation <- file.path(rcode_root, file)
  if (file.exists(implementation)) source(implementation, local = module)
}
required <- c("classify_tts_session", "run_tts_session_classification", "run_tts_session_classification_batch")
missing <- required[!vapply(required, exists, logical(1), envir = module, mode = "function", inherits = FALSE)]
if (length(missing)) stop("Missing TTS classification functions: ", paste(missing, collapse = ", "), call. = FALSE)

test_classification_thresholds(module)
test_classification_availability_and_keys(module)
hash_helpers <- new.env(parent = globalenv())
source(file.path(rcode_root, "run_tts_cv.R"), local = hash_helpers)
test_classification_runners(module, rcode_root, hash_helpers$tts_cv_sha256)
cat("All TTS primary session classification tests passed.\n")
