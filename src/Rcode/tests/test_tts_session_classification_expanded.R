# Acceptance tests for observed session evidence and all seven TTS rules.

# Return the src/Rcode path as an absolute character scalar.
get_expanded_classification_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  dirname(dirname(normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)))
}

# Return all supported rule IDs as character(7), with the agreement rules first.
# Input: none. Rule IDs are unitless.
expanded_rule_ids <- function() {
  c("fitted_primary", "fitted_iqr_325", "slow_15", "slow_18", "fitted_modified", "observed_iqr_3", "observed_iqr_325")
}

# Build one synthetic criterion result and support row.
# Args: observed numeric(n) TTS in choices, B signed slope in choices per
# previous rewarded trial, A and iqr in choices, fit status and identity keys
# character scalars. Returns list(result, support) as in the criterion runner.
make_expanded_classification_fixture <- function(observed = c(0, 2, 2, 5, 6, 8), B = 0.25, A = 4, iqr = 3,
                                                 status = "ok", mouse = "A", session = "A_2026-02-01_080000") {
  count <- length(observed)
  indexes <- 2L * seq_len(count)
  side <- rep(c("right", "left"), length.out = count)
  nrew <- rep(0:5, length.out = count)
  blocks <- data.frame(row_id = if (count) paste(mouse, session, indexes, sep = "::") else character(),
                       mouse = rep(mouse, count), session = rep(session, count), block_ix = indexes,
                       tts = observed, nrew = nrew, side = factor(side, levels = c("right", "left")),
                       fold_id = if (count >= 5L) rep(1:3, length.out = count) else rep(NA_integer_, count))
  fitted <- (if (is.finite(A)) A else 4) + (if (is.finite(B)) B else 0.25) * nrew
  residual <- observed - fitted
  features <- data.frame(mouse = mouse, session = session, model_formula = "rewards_plus_side", model_type = "elastic_net",
                         alpha = 0.5, lambda_choice = "lambda.min", n_valid_blocks = count,
                         average_reward_slope = B, average_intercept = A, residual_iqr = iqr,
                         residual_sd = if (status == "ok") stats::sd(residual) else NA_real_,
                         residual_mad_raw = if (status == "ok") stats::mad(residual, constant = 1) else NA_real_,
                         status = status, reason = if (status == "ok") "" else "Synthetic saved fit unavailable",
                         warnings = "Saved synthetic warning", left_intercept_extrapolated = if (count) TRUE else NA)
  predictions <- blocks
  predictions$model_formula <- rep("rewards_plus_side", count)
  predictions$lambda_choice <- rep("lambda.min", count)
  predictions$predicted_tts <- fitted
  predictions$residual <- residual
  if (status != "ok") predictions <- predictions[FALSE, , drop = FALSE]
  support <- data.frame(mouse = mouse, session = session, n_eligible = count, n_original = count + 2L,
                        n_excluded = 2L, n_invalid_tts = 1L, last_block_ix = 2L * (count + 1L),
                        truncation = "unknown", task_contingencies = "unknown")
  list(result = list(blocks = blocks, features = features, predictions = predictions,
                     meta = list(cache_key = list(mouse = mouse, session = session))), support = support)
}

# Apply the expanded pure API. Args: module environment and fixture list.
# Returns one evidence row and seven labels, preserving estimate units.
classify_expanded_fixture <- function(module, fixture) {
  result <- module$classify_tts_session_expanded(fixture$result, fixture$support)
  stopifnot(is.data.frame(result$session), nrow(result$session) == 1L,
            is.data.frame(result$labels), identical(result$labels$rule_id, expanded_rule_ids()),
            all(result$labels$rule_version == "1"), all(result$labels$session == fixture$support$session),
            all(result$labels$mouse == fixture$support$mouse), result$session$label == result$labels$label[1L])
  result
}

# Hand-check observed type-7 estimates and their distinction from residual spread.
# Args: module environment. Returns invisible NULL; TTS statistics are choices.
test_expanded_observed_features <- function(module) {
  result <- classify_expanded_fixture(module, make_expanded_classification_fixture())
  row <- result$session
  expected <- c(median_tts = 3.5, p90_tts = 7, observed_iqr = 3.75, observed_mad_raw = 2)
  stopifnot(isTRUE(all.equal(unlist(row[names(expected)]), expected)),
            identical(row$n_tts_gt5, 2L), row$n_eligible == 6L, row$n_original == 8L,
            row$n_invalid_tts == 1L, row$last_block_ix == 14L,
            isTRUE(all.equal(row$pct_tts_gt5, 100 / 3)), row$residual_iqr == 3,
            identical(row$warnings, "Saved synthetic warning"), isTRUE(row$left_intercept_extrapolated),
            identical(row$task_contingencies, "unknown"))
  invisible(NULL)
}

# Check signed slope, inclusive location/spread and rational percentage boundaries.
# Args: module environment. Returns invisible NULL. The threshold neighbors use
# binary double precision, and delayed TTS counts use strictly greater than five.
test_expanded_boundaries <- function(module) {
  eps <- .Machine$double.eps
  for (B in c(-0.5 - eps, -0.5, -0.5 + eps, -0.4 - eps, -0.4, 0.4, 0.4 + eps, 0.5 - eps, 0.5, 0.5 + eps)) {
    rows <- classify_expanded_fixture(module, make_expanded_classification_fixture(B = B))$labels
    expected <- rep(abs(B) < 0.5, nrow(rows))
    expected[rows$rule_id == "fitted_modified"] <- abs(B) <= 0.4
    stopifnot(identical(rows$slope_pass, expected))
  }
  for (iqr in c(3, 3 + 2 * eps, 3.25, 3.25 + 2 * eps)) {
    labels <- classify_expanded_fixture(module, make_expanded_classification_fixture(iqr = iqr))$labels
    rows <- labels[match(c("fitted_primary", "fitted_iqr_325", "fitted_modified"), labels$rule_id), ]
    stopifnot(identical(rows$spread_pass, iqr <= c(3, 3.25, 3.25)))
  }
  for (observed in list(c(0, 1, 4, 4, 5, 6), c(0, 1, 2, 4, 4, 5, 5, 6))) {
    fixture <- make_expanded_classification_fixture(observed = observed, A = 4 + 4 * eps)
    result <- classify_expanded_fixture(module, fixture)
    rows <- result$labels[result$labels$rule_id %in% c("observed_iqr_3", "observed_iqr_325"), ]
    stopifnot(result$session$median_tts == 4, result$session$observed_iqr %in% c(3, 3.25),
              all(rows$location_pass), identical(rows$spread_pass, result$session$observed_iqr <= c(3, 3.25)),
              !result$labels$location_pass[1L])
  }
  cases <- data.frame(n = c(20L, 20L, 50L, 50L), slow = c(3L, 4L, 9L, 10L),
                      pass15 = c(TRUE, FALSE, FALSE, FALSE), pass18 = c(TRUE, FALSE, TRUE, FALSE))
  for (index in seq_len(nrow(cases))) {
    case <- cases[index, ]
    observed <- c(rep(3, case$n - case$slow - 2L), 5, 5, rep(6, case$slow))
    result <- classify_expanded_fixture(module, make_expanded_classification_fixture(observed = observed))
    stopifnot(identical(result$session$n_tts_gt5, case$slow),
              identical(result$labels$spread_pass[result$labels$rule_id == "slow_15"], case$pass15),
              identical(result$labels$spread_pass[result$labels$rule_id == "slow_18"], case$pass18))
  }
  invisible(NULL)
}

# Check failure combinations, missing component evidence and four-rule agreement.
# Args: module environment. Returns invisible NULL. Missing feature values
# do not suppress calculable flags or unrelated observed-rule evaluations.
test_expanded_availability_and_agreement <- function(module) {
  combinations <- expand.grid(slope = c(FALSE, TRUE), intercept = c(FALSE, TRUE), spread = c(FALSE, TRUE))
  for (index in seq_len(nrow(combinations))) {
    failed <- unlist(combinations[index, ])
    fixture <- make_expanded_classification_fixture(B = if (failed[1L]) 0.5 else 0.25,
                                                    A = if (failed[2L]) 5 else 4, iqr = if (failed[3L]) 4 else 3)
    row <- classify_expanded_fixture(module, fixture)$labels[1L, ]
    expected <- if (any(failed)) paste(names(failed)[failed], collapse = "+") else NA_character_
    stopifnot(identical(row$failure_combination, expected))
  }

  fast <- c(1, 1, 2, 2, 3, 3)
  all_met <- classify_expanded_fixture(module, make_expanded_classification_fixture(fast, B = 0.45))
  stopifnot(all_met$session$agreement == "all_met", all(all_met$labels$label[1:4] == "criterion-met"),
            all_met$labels$label[5L] == "criterion-unmet")
  all_unmet <- classify_expanded_fixture(module, make_expanded_classification_fixture(fast, A = 5))
  stopifnot(all_unmet$session$agreement == "all_unmet", all(all_unmet$labels$label[1:4] == "criterion-unmet"),
            all(all_unmet$labels$label[6:7] == "criterion-met"))
  mixed <- classify_expanded_fixture(module, make_expanded_classification_fixture(fast, iqr = 3.25))
  stopifnot(mixed$session$agreement == "mixed", mixed$session$label == "criterion-unmet")

  partial <- classify_expanded_fixture(module, make_expanded_classification_fixture(fast, iqr = NA_real_))
  stopifnot(partial$session$agreement == "unavailable", partial$labels$label[1L] == "unavailable",
            isTRUE(partial$labels$slope_pass[1L]), isTRUE(partial$labels$location_pass[1L]), is.na(partial$labels$spread_pass[1L]),
            all(partial$labels$label[c(3:4, 6:7)] == "criterion-met"), is.na(partial$labels$failure_combination[1L]))
  skipped <- classify_expanded_fixture(module, make_expanded_classification_fixture(fast, B = NA_real_, status = "fit_error"))
  stopifnot(all(skipped$labels$label == "unavailable"), all(is.na(skipped$labels$slope_pass)),
            all(skipped$labels$location_pass), all(skipped$labels$spread_pass),
            all(grepl("Synthetic saved fit unavailable", skipped$labels$reason, fixed = TRUE)))
  empty <- classify_expanded_fixture(module, make_expanded_classification_fixture(numeric(), B = NA_real_, A = NA_real_,
                                                                                  iqr = NA_real_, status = "insufficient_blocks"))
  stopifnot(empty$session$n_eligible == 0L, identical(empty$session$n_tts_gt5, 0L),
            all(is.na(empty$session[c("median_tts", "p90_tts", "observed_iqr", "observed_mad_raw", "pct_tts_gt5")])),
            all(empty$labels$label == "unavailable"), empty$session$agreement == "unavailable")
  invisible(NULL)
}

# Write a two-session synthetic criterion source with real output checksums.
# Args: scratch directory path and sha256 hashing function. Returns character
# source directory. All data and hashes are independent of experimental inputs.
write_expanded_classification_source <- function(scratch, sha256) {
  source <- file.path(scratch, "criterion source")
  stopifnot(dir.create(source))
  fixtures <- list(make_expanded_classification_fixture(session = "A_2026-02-03_160000", B = 0.4),
                   make_expanded_classification_fixture(session = "A_2026-02-03_080000", B = -0.5))
  support <- do.call(rbind, lapply(fixtures, `[[`, "support"))
  roster <- support[c("mouse", "session")]
  roster$result_path <- file.path(normalizePath(source), paste0("saved_", seq_len(nrow(roster)), ".rds"))
  for (index in seq_along(fixtures)) saveRDS(fixtures[[index]]$result, roster$result_path[index])
  utils::write.csv(roster, file.path(source, "session_results.csv"), row.names = FALSE)
  utils::write.csv(support[2:1, ], file.path(source, "session_support.csv"), row.names = FALSE)
  key <- list(fit_key = list(input_sha256 = c("session_paths.csv" = paste(rep("c", 64L), collapse = ""))),
              sessions = roster$session)
  saveRDS(list(cache_key = key), file.path(source, "metadata.rds"))
  saveRDS(list(cache_key = key, result_md5 = tools::md5sum(roster$result_path),
               output_sha256 = sha256(source, c("session_results.csv", "session_support.csv", "metadata.rds"))),
          file.path(source, "complete.rds"))
  source
}

# Check persisted expanded output, primary compatibility, scope and cache identity.
# Args: module environment, Rcode absolute path. Returns invisible NULL.
# Check the shared evaluator against the seven established decisions and
# confirm that CSV rules select versions exactly and reject invalid definitions.
# Args: module environment and test directory path. Returns invisible NULL.
test_versioned_rule_evaluation <- function(module, scratch) {
  fixture <- make_expanded_classification_fixture(
    observed = c(rep(3, 17L), rep(6, 3L)), B = -0.4, A = 4, iqr = 3.25)
  evidence <- classify_expanded_fixture(module, fixture)$session
  evidence$pct_tts_gt5 <- 99
  rules <- module$tts_expanded_session_rules()
  evaluated <- module$evaluate_tts_rules(evidence, rules)
  stopifnot(identical(evaluated$rule_id, expanded_rule_ids()),
            identical(evaluated$label, c("criterion-unmet", rep("criterion-met", 6L))),
            all(evaluated$location_pass), identical(evaluated$spread_pass, c(FALSE, rep(TRUE, 6L))))

  evidence$n_tts_gt5 <- NA_integer_
  stopifnot(all(module$evaluate_tts_rules(evidence, rules)$label[3:4] == "unavailable"))
  evidence$fit_status <- "fit_error"
  evidence$reason <- "Synthetic fit failed"
  failed <- module$evaluate_tts_rules(evidence, rules)
  stopifnot(all(failed$label == "unavailable"), all(failed$reason == "Synthetic fit failed"))

  version <- transform(rules[1L, ], rule_version = "02", abs_slope_limit = 0.4,
                       slope_inclusive = TRUE, spread_limit = 3.25)
  path <- file.path(scratch, "rules.csv")
  write <- function(rows) utils::write.csv(rows, path, row.names = FALSE)
  write(version)
  registry <- module$read_tts_rule_registry(path)
  selected <- module$select_tts_rule(registry, "fitted_primary", "02")
  rownames(selected) <- NULL
  stopifnot(identical(selected, version), nrow(registry) == 8L)
  old <- module$select_tts_rule(registry, "fitted_primary", "1")
  evidence$fit_status <- "ok"
  versions <- module$evaluate_tts_rules(evidence, rbind(selected, old))
  stopifnot(identical(versions$rule_version, c("02", "1")),
            identical(versions$label, c("criterion-met", "criterion-unmet")))
  expect_error <- function(expression, pattern) {
    failure <- tryCatch(force(expression), error = identity)
    stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  }
  expect_error(module$select_tts_rule(registry, "fitted_primary", "2"), "rule|version")
  candidates <- list(transform(version, location_field = "p90_tts"),
                     transform(version, spread_field = "observed_mad_raw"),
                     transform(version, slope_inclusive = "yes"),
                     transform(version, spread_limit = Inf),
                     transform(version, rule_version = "1"),
                     version[, setdiff(names(version), "spread_limit")])
  for (invalid in candidates) {
    write(invalid)
    expect_error(module$read_tts_rule_registry(path), "rule|limit|field|column")
  }
  invisible(NULL)
}

# Verify the same saved fits can be published with updated full-history ranks.
# Args: module environment, completed synthetic criterion and scratch paths.
# Returns invisible NULL. Rank is the one-based recorded task position.
test_classification_rank_refresh <- function(module, source, scratch) {
  rules <- module$tts_expanded_session_rules()
  versions <- rbind(rules[1L, ], transform(rules[1L, ], rule_version = "2", abs_slope_limit = 0.6,
                                            spread_limit = 100))
  ranked <- data.frame(mouse = "A", session = c("A_2026-02-03_080000", "A_2026-02-03_160000",
                                                "A_2026-02-04_160000"),
                       session_order = c(2L, 3L, 4L))
  result_paths <- utils::read.csv(file.path(source, "session_results.csv"))$result_path
  hashes <- tools::md5sum(result_paths)
  run <- function(roster) module$run_classification_request(
    source, file.path(scratch, "ranked classification"), NULL, 1L, FALSE, FALSE,
    expanded = TRUE, ranked_roster = roster, rules = versions, reference = versions[2L, ])
  initial <- run(ranked)
  stopifnot(identical(run(ranked), initial))
  updated <- run(transform(ranked, session_order = session_order + 1L))
  stopifnot(!identical(updated, initial), identical(tools::md5sum(result_paths), hashes))
  read <- function(path, table) readRDS(file.path(path, paste0(table, ".rds")))
  first <- read(initial, "sessions")
  refreshed <- read(updated, "sessions")
  labels <- read(updated, "labels")
  key <- match(ranked$session, refreshed$session)
  stopifnot(!anyNA(key), identical(first$session, refreshed$session),
            identical(refreshed$session_order[key], ranked$session_order + 1L),
            identical(first$B, refreshed$B),
            identical(refreshed$label, labels$label[labels$rule_version == "2"]),
            first$label[match("A_2026-02-03_080000", first$session)] == "criterion-met",
            all(labels$label[labels$session == ranked$session[3L]] == "unavailable"),
            identical(read(updated, "metadata")$rules, versions),
            read(updated, "metadata")$rule_version == "2")
  invisible(NULL)
}

test_expanded_classification_runs <- function(module, rcode_root) {
  data_dir <- file.path(dirname(dirname(rcode_root)), "data")
  if (!dir.exists(data_dir)) stopifnot(dir.create(data_dir))
  scratch <- tempfile("test_expanded_classification_", tmpdir = data_dir)
  stopifnot(dir.create(scratch))
  on.exit(unlink(scratch, recursive = TRUE))
  source <- write_expanded_classification_source(scratch, module$tts_cv_sha256)
  output <- file.path(scratch, "output runs")
  session_id <- "A_2026-02-03_160000"
  plan <- module$run_tts_session_classification(source, session_id, output, dry_run = TRUE, expanded = TRUE)
  stopifnot(is.list(plan), !file.exists(output))
  baseline <- module$run_tts_session_classification(source, session_id, output)
  pilot <- module$run_tts_session_classification(source, session_id, output, expanded = TRUE)
  batch <- module$run_tts_session_classification_batch(source, output, workers = 2L, expanded = TRUE)
  primary <- readRDS(file.path(baseline, "labels.rds"))
  sessions <- readRDS(file.path(batch, "sessions.rds"))
  labels <- readRDS(file.path(batch, "labels.rds"))
  pilot_session <- readRDS(file.path(pilot, "sessions.rds"))
  pilot_labels <- readRDS(file.path(pilot, "labels.rds"))
  metadata <- readRDS(file.path(batch, "metadata.rds"))
  marker <- readRDS(file.path(batch, "complete.rds"))
  report <- utils::read.csv(file.path(batch, "labels.csv"), colClasses = c(rule_version = "character"))
  report_keys <- c("mouse", "session", "rule_id", "rule_version", "label")
  stopifnot(length(unique(c(baseline, pilot, batch))) == 3L, nrow(primary) == 1L,
            !file.exists(file.path(baseline, "sessions.rds")),
            nrow(sessions) == 2L, nrow(labels) == 14L, all(sessions$session_order == c(2L, 1L)),
            !anyDuplicated(labels[c("mouse", "session", "rule_id")]),
            identical(pilot_session, sessions[1L, , drop = FALSE]),
            identical(pilot_labels, labels[labels$session == session_id, , drop = FALSE]),
            identical(pilot_labels$label[1L], primary$label), identical(labels[report_keys], report[report_keys]),
            isTRUE(metadata$expanded), setequal(metadata$rules$rule_id, expanded_rule_ids()),
            all(c("sessions.rds", "sessions.csv", "labels.rds", "labels.csv") %in% names(marker$output_sha256)),
            identical(marker$cache_key, metadata$cache_key))
  reused <- module$run_tts_session_classification(source, session_id, output, expanded = TRUE)
  stopifnot(identical(reused, pilot))
  test_versioned_rule_evaluation(module, scratch)
  test_classification_rank_refresh(module, source, scratch)
  corrupted <- pilot_session
  corrupted$B <- -99
  saveRDS(corrupted, file.path(pilot, "sessions.rds"))
  recovered <- module$run_tts_session_classification(source, session_id, output, expanded = TRUE)
  stopifnot(!identical(recovered, pilot), identical(readRDS(file.path(recovered, "sessions.rds")), pilot_session))

  executable <- file.path(R.home("bin"), "Rscript")
  cli_output <- file.path(scratch, "cli dry output")
  cli_args <- c(file.path(rcode_root, "run_tts_session_classification_batch.R"), "--source-run", source,
                "--output-root", cli_output, "--workers", "1", "--expanded", "--dry-run")
  cli <- system2(executable, shQuote(cli_args), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(cli, "status")), length(cli) > 0L, !file.exists(cli_output))
  cat("\n", file = file.path(source, "session_support.csv"), append = TRUE)
  failed <- tryCatch(module$run_tts_session_classification(source, session_id, output, expanded = TRUE), error = identity)
  stopifnot(inherits(failed, "error"), grepl("SHA-256|checksum|digest", conditionMessage(failed), ignore.case = TRUE))
  invisible(NULL)
}

rcode_root <- get_expanded_classification_test_root()
fixture <- make_expanded_classification_fixture()
stopifnot(identical(fixture$result$blocks$tts, c(0, 2, 2, 5, 6, 8)), sum(fixture$result$blocks$tts > 5) == 2L)
module <- new.env(parent = globalenv())
source(file.path(rcode_root, "run_tts_session_classification_batch.R"), local = module)
if (!exists("classify_tts_session_expanded", envir = module, mode = "function", inherits = FALSE)) {
  stop("Missing expanded TTS classification function: classify_tts_session_expanded", call. = FALSE)
}

test_expanded_observed_features(module)
test_expanded_boundaries(module)
test_expanded_availability_and_agreement(module)
test_expanded_classification_runs(module, rcode_root)
cat("All expanded TTS session classification tests passed.\n")
