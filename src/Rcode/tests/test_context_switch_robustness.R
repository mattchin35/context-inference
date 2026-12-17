# Tests for descriptive robustness using synthetic saved analysis products.

# Input: sourced robustness module. Checks leave-one-mouse-out means in the
# recorded units, a shift across or to zero, and a group with one paired mouse.
test_robustness_influence <- function(module) {
  differences <- rbind(
    data.frame(comparison = "whole_session", outcome = "switch_persistence", contrast = "average",
               mouse = c("A", "B", "C"), difference = c(10, -4, -2), units = "percentage points"),
    data.frame(comparison = "recorded_order", outcome = "session_order", contrast = "shift",
               mouse = c("A", "B", "C"), difference = c(2, -2, 3), units = "recorded-session positions"),
    data.frame(comparison = "five_fold_heldout", outcome = "switch_persistence", contrast = "average",
               mouse = "A", difference = 3, units = "percentage points"))
  result <- module$summarize_robustness_influence(differences[c(7L, 4:6, 3:1), ])
  p <- subset(result$summary, comparison == "whole_session")
  omitted <- subset(result$omissions, comparison == "whole_session" & omitted_mouse == "A")
  stopifnot(p$n_paired == 3L, isTRUE(all.equal(p$full_mean, 4 / 3)),
            p$minimum_omitted_mean == -3, p$maximum_omitted_mean == 4,
            p$largest_change_mouse == "A", isTRUE(all.equal(p$largest_absolute_change, 13 / 3)),
            p$any_shift_to_or_across_zero, omitted$omitted_mean == -3, omitted$shift_to_or_across_zero)
  reach <- subset(result$omissions, comparison == "recorded_order" & omitted_mouse == "C")
  stopifnot(reach$omitted_mean == 0, reach$units == "recorded-session positions", reach$shift_to_or_across_zero)
  single <- subset(result$summary, comparison == "five_fold_heldout")
  stopifnot(single$n_paired == 1L, single$full_mean == 3, is.na(single$minimum_omitted_mean),
            nzchar(single$reason), !any(result$omissions$comparison == "five_fold_heldout"))
}

# Inputs: mouse/contrast/portion strings, integer outer folds and effects in
# percentage points. Returns saved-shape paired fold rows for one outcome.
robustness_fold_fixture <- function(mouse, contrast, portion, folds, effects, design = "five_fold") {
  data.frame(mouse = mouse, design = design, portion = portion, outcome = "switch_persistence",
             stratum = "combined", measure = "choice_probability", contrast = contrast,
             fold = folds, difference_pp = effects, paired = TRUE)
}

# Input: sourced module. Checks original and matched means, equal n with
# different IDs, within-design fold intersections, and skipping same support.
test_robustness_membership <- function(module) {
  fold <- do.call(rbind, list(
    robustness_fold_fixture("A", "choice_1", "shared", 1:4, c(2, 4, 8, 16)),
    robustness_fold_fixture("A", "choice_1", "heldout", 2:5, c(-4, -8, -12, 24)),
    robustness_fold_fixture("B", "choice_1", "shared", 1:3, rep(2, 3L)),
    robustness_fold_fixture("C", "choice_1", "heldout", 1:3, rep(4, 3L)),
    robustness_fold_fixture("C", "choice_1", "heldout", 6:10, rep(5, 5L), design = "ten_fold"),
    robustness_fold_fixture("A", "choice_2", "shared", 1:3, c(1, 4, 5)),
    robustness_fold_fixture("A", "choice_2", "heldout", c(1:2, 4L), c(1, 4, 5)),
    robustness_fold_fixture("A", "choice_3", "shared", 1:3, c(2, 4, 6)),
    robustness_fold_fixture("A", "choice_3", "heldout", 1:3, c(3, 5, 7)),
    robustness_fold_fixture("A", "average", "shared", 1:3, c(1, 2, 3)),
    robustness_fold_fixture("A", "average", "heldout", 3:5, c(3, 4, 5)),
    robustness_fold_fixture("B", "choice_4", "shared", 1:3, c(1, 2, 3)),
    robustness_fold_fixture("C", "choice_4", "heldout", 1:3, c(2, 3, 4))))
  keys <- c("mouse", "design", "portion", "outcome", "stratum", "measure", "contrast")
  by_cell <- split(fold, fold[keys], drop = TRUE)
  mouse <- do.call(rbind, lapply(by_cell, function(rows) {
    transform(rows[1L, keys], difference_pp = mean(rows$difference_pp), paired = TRUE,
              n_paired_folds = nrow(rows), fold_ids = paste(sort(rows$fold), collapse = ";"))
  }))
  reference <- data.frame(mouse = c("B", "C"), outcome = "switch_persistence", contrast = "choice_1",
                          difference_pp = c(-2, 3))
  result <- module$compare_robustness_membership(reference, mouse, fold)
  within <- subset(result, left_comparison == "five_fold_shared" & right_comparison == "five_fold_heldout" &
                     outcome == "switch_persistence")
  one <- subset(within, contrast == "choice_1")
  stopifnot(nrow(one) == 1L, one$n_left == 2L, one$n_right == 2L, one$left_mouse_ids == "A;B",
            one$right_mouse_ids == "A;C", one$match_status == "matched", one$n_matched == 1L,
            one$matched_mouse_ids == "A", one$lost_left_mouse_ids == "B", one$lost_right_mouse_ids == "C",
            isTRUE(all.equal(one$original_left_mean_pp, 4.75)), one$original_right_mean_pp == 2,
            isTRUE(all.equal(one$matched_left_mean_pp, 28 / 3)), one$matched_right_mean_pp == -8)
  failed <- subset(within, contrast %in% c("choice_2", "choice_4", "average"))
  stopifnot(nrow(failed) == 3L, all(failed$match_status == "unavailable"),
            all(failed$n_matched == 0L), all(is.na(failed$matched_left_mean_pp)))
  same <- subset(within, contrast == "choice_3")
  stopifnot(same$match_status == "identical", is.na(same$matched_left_mean_pp),
            same$original_left_mean_pp == 4, same$original_right_mean_pp == 5)
  across <- subset(result, left_comparison == "five_fold_heldout" & right_comparison == "ten_fold_heldout" &
                     outcome == "switch_persistence" & contrast == "choice_1")
  stopifnot(across$match_status == "matched", across$matched_mouse_ids == "C",
            across$matched_left_mean_pp == 4, across$matched_right_mean_pp == 5)
}

# Input: sourced module. Verifies fold appearances and distinct contributing
# sessions stay separate. Counts are dimensionless block and session counts.
test_robustness_support <- function(module) {
  fold <- data.frame(design = "five_fold", portion = "heldout", mouse = "A",
                     outcome = "switch_persistence", stratum = "combined", measure = "choice_probability",
                     label = "criterion-met", position = 1L, fold = 1:3, mean = c(0.5, 1, NA),
                     session_ids = c("A1;A2", "A1", ""), n_sessions = c(2L, 1L, 0L),
                     blocks = c(8L, 1L, 0L), starting_blocks = 0L, remaining_blocks = 0L,
                     single_session = c(FALSE, TRUE, FALSE), single_block = c(FALSE, TRUE, FALSE))
  summary <- module$summarize_robustness_support(fold)
  stopifnot(nrow(summary) == 1L, summary$n_sessions == 2L, summary$session_ids == "A1;A2",
            summary$n_session_fold_appearances == 3L, summary$n_supported_folds == 2L,
            summary$fold_ids == "1;2", summary$blocks == 9L,
            summary$any_single_session, summary$any_single_block)
}

# Input: one-row owner with mouse and session identifiers. Returns saved
# evidence for an opening block, two invalid blocks and an extra terminal.
robustness_block_fixture <- function(owner) {
  evidence <- owner[rep(1L, 4L), c("mouse", "session")]
  evidence$block_ix <- 10:13
  evidence$row_id <- c(paste(owner$session, 10:12, sep = "::"), NA_character_)
  evidence$block_position <- 1:4
  evidence$in_frozen_audit <- c(TRUE, TRUE, TRUE, FALSE)
  evidence$is_first_block <- c(TRUE, FALSE, FALSE, FALSE)
  evidence$is_last_block <- c(FALSE, FALSE, TRUE, FALSE)
  evidence$included <- c(FALSE, FALSE, FALSE, NA)
  evidence$exclusion_reason <- c("first_block;invalid_tts", "invalid_tts;invalid_nrew", "invalid_tts", NA)
  evidence$context_changed <- c(FALSE, TRUE, TRUE, TRUE)
  evidence$persistence_included <- c(NA, FALSE, FALSE, FALSE)
  evidence$persistence_exclusion_reason <- c(NA, "no_choice_before_switch", "experimenter_reward_before_switch",
                                             "no_switch_before_block_end")
  evidence$persistence_n_trials <- c(0L, 7L, 5L, 1L)
  evidence$persistence_n_choices <- 0L
  evidence$persistence_last_position <- NA_integer_
  evidence$accuracy_included <- c(TRUE, FALSE, TRUE, FALSE)
  evidence$accuracy_exclusion_reason <- c("", "no_correct_before_block_end", "", "no_correct_before_block_end")
  evidence$accuracy_n_trials <- c(5L, 7L, 5L, 1L)
  evidence$accuracy_n_choices <- c(5L, 0L, 1L, 0L)
  evidence$accuracy_last_position <- c(4L, NA, 0L, NA)
  evidence
}

# Input: sourced module. Checks original boundaries, denominator populations,
# overlapping reason tokens, and repeated evidence for the same block.
test_robustness_block_audit <- function(module) {
  label <- data.frame(mouse = "A", session = "A1", label = "criterion-unmet")
  blocks <- robustness_block_fixture(label)
  result <- module$audit_robustness_blocks(rbind(blocks, blocks[rep(2L, 6L), ]), label)
  summary <- result$summary
  invalid <- subset(result$block_reasons, outcome == "tts" & reason == "invalid_tts")
  stopifnot(nrow(invalid) == 2L, sum(invalid$is_last_block) == 1L,
            !any(result$block_reasons$block_ix == 13L), all(result$block_reasons$label == label$label))
  tts <- subset(summary, outcome == "tts" & reason == "invalid_tts")
  stopifnot(sum(tts$n_blocks) == 2L, all(tts$n_total == 3L))
  p <- subset(summary, outcome == "switch_persistence" & reason == "no_choice_before_switch")
  a <- subset(summary, outcome == "post_first_correct_accuracy" & reason == "no_correct_before_block_end")
  short <- subset(summary, outcome == "post_first_correct_accuracy" & reason == "ended_before_choice" & position == 1L)
  stopifnot(sum(p$n_blocks) == 1L, all(p$n_total == 2L),
            sum(a$n_blocks) == 1L, all(a$n_total == 3L),
            sum(short$n_blocks) == 1L, all(short$n_total == 2L))
}

# Input: roster with whole labels and flags. Returns one synthetic split label
# per session and fold, with saved primary method identifiers.
robustness_split_labels <- function(whole) {
  plan <- data.frame(design = rep(c("five_fold", "ten_fold", "chronological"), c(5L, 10L, 1L)),
                     fold = c(1:5, 1:10, 1L))
  fits <- merge(whole, plan, by = NULL)
  fits$fit_status <- ifelse(fits$label == "unavailable", "insufficient_blocks", "ok")
  fits
}

# Input: sourced module. Tests split-label denominators, changed flags,
# no valid labels, and separate chronological summaries.
test_robustness_stability <- function(module) {
  whole <- data.frame(mouse = "A", session = c("A1", "A2"),
                      rule_id = "fitted_primary", rule_version = "1",
                      label = c("criterion-met", "criterion-unmet"),
                      slope_pass = c(TRUE, FALSE), intercept_pass = TRUE, iqr_pass = TRUE)
  fits <- robustness_split_labels(whole)
  changed <- with(fits, session == "A1" & design == "five_fold" & fold == 2L)
  fits$label[changed] <- "criterion-unmet"
  fits[changed, c("slope_pass", "iqr_pass")] <- FALSE
  unavailable <- with(fits, session == "A2" | (design == "five_fold" & fold == 3L))
  fits$fit_status[unavailable] <- "insufficient_blocks"
  fits$label[unavailable] <- "unavailable"
  fits[unavailable, c("slope_pass", "intercept_pass", "iqr_pass")] <- NA
  result <- module$summarize_robustness_label_stability(fits, whole)
  p <- subset(result$sessions, session == "A1" & design == "five_fold")
  stopifnot(nrow(result$sessions) == 4L, nrow(result$chronological) == 2L, p$n_met == 3L, p$n_unmet == 1L,
            p$n_unavailable == 1L, p$n_valid == 4L, p$fraction_met == .75, p$fraction_agree == .75)
  no_fit <- subset(result$sessions, session == "A2")
  stopifnot(all(no_fit$n_valid == 0L), all(is.na(no_fit$fraction_met) & is.na(no_fit$fraction_agree)))
  changes <- result$changed_conditions
  stopifnot(nrow(changes) == 1L, changes$session == "A1", changes$fold == 2L,
            changes$slope_changed, !changes$intercept_changed, changes$iqr_changed,
            subset(result$by_mouse, mouse == "A" & design == "five_fold")$n_sessions_with_both == 1L)
}

# Inputs: writable saved run and named files containing numeric/provenance
# data. Publishes their synthetic completion marker using exact SHA-256.
mark_robustness_fixture <- function(module, directory, files, key) {
  marker <- key
  marker$output_sha256 <- module$tts_cv_sha256(directory, files)
  saveRDS(marker, file.path(directory, "complete.rds"))
}

# Inputs: sourced module and synthetic writable root. Returns two completed
# saved input runs, canonical tables and the exact omission IDs. There are no
# original trials, frozen CSVs or fitted model objects.
make_robustness_runner_fixture <- function(module, root, alternate = FALSE, without_results = integer()) {
  omit <- c("CT016_2026-04-17_142927", "CT016_2026-04-20_144511",
            "CT017_2026-04-16_151502", "CT017_2026-04-17_131606")
  roster <- data.frame(mouse = rep(c("CT016", "CT017"), c(3L, 4L)),
    session = c(omit[1:2], "CT016_2026-05-02_123412", omit[3:4],
                "CT017_2026-05-02_120511", "CT017_2026-05-03_121501"))
  labels <- transform(roster, rule_id = "fitted_primary", rule_version = "1",
                      label = c("criterion-unmet", "criterion-met", rep("criterion-unmet", 3L),
                                "criterion-met", "criterion-unmet"))
  rule <- module$tts_expanded_session_rules()[1L, ]
  if (alternate) {
    rule <- transform(module$tts_expanded_session_rules()[3L, ], rule_version = "2", spread_limit = 16)
    labels$rule_id <- rule$rule_id
    labels$rule_version <- rule$rule_version
    labels$label[6:7] <- rev(labels$label[6:7])
  }
  labels$slope_pass <- labels$label == "criterion-met"
  labels$intercept_pass <- labels$iqr_pass <- TRUE
  if (alternate) labels$location_pass <- labels$spread_pass <- TRUE
  labels$reason <- ""
  fits <- robustness_split_labels(labels)
  counts <- merge(roster, module$heldout_count_grid(), by = NULL)
  counts$blocks <- ifelse(counts$stratum %in% c("combined", "right", "L_to_R"), 10L, 0L)
  # The omitted CT017 sessions contribute no successes after the anchor.
  success <- c(0L, 6L, 4L, 0L, 0L, 8L, 4L)
  counts$successes <- ifelse(counts$blocks == 0L, 0L,
    ifelse(counts$position == 0L, counts$blocks, success[match(counts$session, roster$session)]))
  splits <- merge(merge(counts, unique(fits[c("design", "fold")]), by = NULL),
                  data.frame(portion = c("shared", "heldout")), by = NULL)
  owner_status <- transform(roster, status = "produced", reason = "")
  owner_status$status[without_results] <- "unavailable"
  owner_status$reason[without_results] <- "no_block_audit"
  fit_rows <- fits$session %in% roster$session[without_results]
  split_rows <- splits$session %in% roster$session[without_results]
  fits$label[fit_rows] <- "unavailable"
  fits$fit_status[fit_rows] <- "no_block_audit"
  fits$reason[fit_rows] <- "no_block_audit"
  splits[split_rows, c("successes", "blocks")] <- NA_integer_
  if (length(without_results)) splits$unavailable_reason <- ifelse(split_rows, "no_block_audit", "")
  reference <- module$summarize_heldout_reference(list(counts = counts, labels = labels), roster,
    list(id = rule$rule_id, version = rule$rule_version), FALSE)
  split <- if (alternate || length(without_results)) {
    module$summarize_heldout_choices(splits, fits, roster, rule = rule)
  } else module$summarize_heldout_choices(splits, fits, roster)
  run_dir <- file.path(root, "saved cohort")
  order_dir <- file.path(root, "saved order report")
  dir.create(run_dir)
  dir.create(order_dir)
  index <- roster[owner_status$status == "produced", ]
  index$result_path <- file.path(root, paste0(index$session, " saved result.rds", recycle0 = TRUE))
  index$result_sha256 <- character(nrow(index))
  for (position in seq_len(nrow(index))) {
    evidence <- robustness_block_fixture(index[position, c("mouse", "session")])
    # Only published session evidence and tables are needed by R1.
    saved <- list(block_evidence = evidence, split_labels = fits[fits$session == index$session[position], ],
                  choice_counts = splits[splits$session == index$session[position], ])
    saveRDS(saved, index$result_path[position])
    index$result_sha256[position] <- module$tts_cv_sha256(dirname(index$result_path[position]),
                                                          basename(index$result_path[position]))[[1L]]
  }
  tables <- list(reference = reference, split = split, split_labels = fits, session_index = index, choice_counts = splits)
  if (alternate || length(without_results)) tables$session_status <- owner_status
  archived_classifier <- file.path(root, "original classifier deliberately absent")
  source_hash <- paste(rep("a", 64L), collapse = "")
  cache_key <- list(scope = list(type = "cohort", sessions = roster), session_index = index)
  metadata <- list(scope = cache_key$scope, rule_id = rule$rule_id, rule_version = rule$rule_version, cache_key = cache_key,
                   classification_run = archived_classifier,
                   input_sha256 = stats::setNames(source_hash, file.path(archived_classifier, "complete.rds")))
  if (alternate || length(without_results)) metadata$rule <- rule
  saveRDS(tables, file.path(run_dir, "tables.rds"))
  saveRDS(metadata, file.path(run_dir, "metadata.rds"))
  mark_robustness_fixture(module, run_dir, c("tables.rds", "metadata.rds"), list(cache_key = cache_key))
  order_points <- transform(labels[c("mouse", "session", "label")],
                            session_date = as.Date(substr(session, 7L, 16L)), session_order = c(1:3, 1:4),
                            reason = "")
  ordered <- module$summarize_session_order(order_points)
  ordered <- c(ordered, module$compare_session_order(ordered$mouse_groups))
  order_metadata <- list(scope = metadata$scope, rule_id = rule$rule_id, rule_version = rule$rule_version,
                         source_run = archived_classifier, source_marker_sha256 = source_hash)
  if (alternate || length(without_results)) order_metadata$rule <- rule
  saveRDS(ordered, file.path(order_dir, "session_order_summary.rds"))
  saveRDS(order_metadata, file.path(order_dir, "metadata.rds"))
  mark_robustness_fixture(module, order_dir, c("session_order_summary.rds", "metadata.rds"), list(metadata = order_metadata))
  list(run_dir = run_dir, order_dir = order_dir, tables = tables, omit = omit, order = ordered)
}

# Inputs: descriptive omission table. Verifies matched contributor arithmetic,
# no available contrast left from the lost arm and no inferential statistics.
check_robustness_omissions <- function(observed) {
  selected <- subset(observed, outcome == "post_first_correct_accuracy" & contrast == "average")
  stopifnot(setequal(selected$comparison, c("whole_session", "five_fold_shared", "five_fold_heldout")),
            all(selected$n_paired_original == 2L), all(selected$n_paired_omitted == 1L),
            all(selected$mice_original == "CT016;CT017"), all(selected$mice_omitted == "CT017"),
            all(abs(selected$original_mean_pp - mean(c(40, 80 - 40 / 3))) < 1e-12),
            all(abs(selected$omitted_mean_pp - 40) < 1e-12),
            all(abs(selected$change_pp - (40 - mean(c(40, 80 - 40 / 3)))) < 1e-12),
            !any(grepl("(^p_|^ci_|statistic|^d_z$)", names(observed))))
}

# Inputs: expression and expected error pattern. Returns NULL after checking
# the intended failure from saved-file integrity or membership validation.
expect_robustness_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Inputs: sourced module and synthetic saved inputs. Checks no fit/test
# calls, provenance validation, and immutable runner publication.
test_robustness_runner <- function(module, fixture, script, root) {
  cannot_recompute <- function(...) stop("Robustness attempted to fit or test.")
  module$fit_heldout_session_labels <- module$fit_block_glmnet_cv <- cannot_recompute
  module$infer_choice_differences <- module$summarize_paired_inference <- cannot_recompute
  omissions <- module$summarize_robustness_omissions(fixture$tables, fixture$omit)
  check_robustness_omissions(omissions)
  unavailable <- module$summarize_robustness_omissions(fixture$tables,
    fixture$tables$reference$labels$session[fixture$tables$reference$labels$label == "criterion-met"])
  stopifnot(all(unavailable$n_paired_omitted == 0L), all(is.na(unavailable$omitted_mean_pp)))

  inputs <- c(file.path(fixture$run_dir, c("tables.rds", "metadata.rds", "complete.rds")),
              file.path(fixture$order_dir, c("session_order_summary.rds", "metadata.rds", "complete.rds")),
              fixture$tables$session_index$result_path)
  before <- tools::md5sum(inputs)
  output <- module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir)
  args <- c("--vanilla", script, "--run-dir", fixture$run_dir, "--order-run", fixture$order_dir)
  response <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), shQuote(args), stdout = TRUE, stderr = TRUE))
  if (!is.null(attr(response, "status"))) stop(paste(response, collapse = "\n"))
  siblings <- list.dirs(root, full.names = TRUE, recursive = FALSE)
  siblings <- siblings[grepl("^context_switch_robustness_[0-9]", basename(siblings))]
  stopifnot(length(siblings) == 2L, output %in% siblings, identical(before, tools::md5sum(inputs)))
  for (report in siblings) {
    marker <- readRDS(file.path(report, "complete.rds"))
    required <- c("tables.rds", "metadata.rds", "SUMMARY.md", "run.log")
    stopifnot(all(required %in% names(marker$output_sha256)),
              identical(marker$output_sha256, module$tts_cv_sha256(report, names(marker$output_sha256))),
              any(grepl("context_switch_robustness[.]R$", names(marker$output_sha256))))
    tables <- readRDS(file.path(report, "tables.rds"))
    stopifnot(all(c("influence", "membership", "support", "block_audit", "label_stability", "omissions") %in% names(tables)),
              any(tables$support$design == "whole_session"))
    check_robustness_omissions(tables$omissions)
    summary <- readLines(file.path(report, "SUMMARY.md"))
    stopifnot(any(grepl("0 of 7 sessions had both labels.*35 of 35", summary)),
              any(grepl("0 of 7 sessions had both labels.*70 of 70", summary)),
              any(grepl("Chronological split.*7 of 7", summary)))
  }
  path <- fixture$tables$session_index$result_path[1L]
  original <- readBin(path, "raw", n = file.info(path)$size)
  cat("tampered session", file = path, append = TRUE)
  tryCatch(expect_robustness_error(module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir),
                                    "integrity|SHA-256|hash"),
           finally = writeBin(original, path))
  order_path <- file.path(fixture$order_dir, "session_order_summary.rds")
  cat("tampered order", file = order_path, append = TRUE)
  expect_robustness_error(module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir), "integrity|SHA-256|hash")
  changed <- fixture$order
  changed$session_points$label[1L] <- "criterion-met"
  saveRDS(changed, order_path)
  order_meta <- readRDS(file.path(fixture$order_dir, "metadata.rds"))
  mark_robustness_fixture(module, fixture$order_dir, c("session_order_summary.rds", "metadata.rds"),
                         list(metadata = order_meta))
  expect_robustness_error(module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir),
                          "membership|label")
}

# Inputs: robustness module and scratch directory. Verifies the historical
# omission keeps the alternative labels and checks skipped/promised results.
test_versioned_robustness <- function(module, scratch) {
  root <- file.path(scratch, "alternate robustness inputs")
  dir.create(root)
  fixture <- make_robustness_runner_fixture(module, root, alternate = TRUE, without_results = 1L)
  historical <- module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir, historical = TRUE)
  saved <- readRDS(file.path(historical, "metadata.rds"))
  tables <- readRDS(file.path(historical, "tables.rds"))
  omitted <- subset(tables$omissions, outcome == "post_first_correct_accuracy" & contrast == "average")
  stopifnot(saved$rule_id == "slow_15", saved$rule_version == "2", saved$rule$spread_field == "pct_tts_gt5",
            setequal(saved$scope$sessions$session, fixture$tables$session_status$session),
            all(tables$session_status$reason[tables$session_status$status == "unavailable"] == "no_block_audit"),
            nrow(omitted) == 3L, all(omitted$n_paired_omitted == 1L),
            all(abs(omitted$omitted_mean_pp + 40) < 1e-12))
  current <- module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir, historical = FALSE)
  stopifnot(!nrow(readRDS(file.path(current, "tables.rds"))$omissions))
  unlink(fixture$tables$session_index$result_path[1L])
  expect_robustness_error(module$run_context_switch_robustness(fixture$run_dir, fixture$order_dir, historical = FALSE),
                          "result|integrity|missing")

  empty_root <- file.path(scratch, "empty robustness inputs")
  dir.create(empty_root)
  empty <- make_robustness_runner_fixture(module, empty_root, alternate = TRUE, without_results = 1:7)
  report <- module$run_context_switch_robustness(empty$run_dir, empty$order_dir, historical = FALSE)
  tables <- readRDS(file.path(report, "tables.rds"))
  stopifnot(nrow(tables$session_status) == 7L, all(tables$session_status$status == "unavailable"),
            any(is.finite(tables$influence$summary$full_mean[tables$influence$summary$comparison == "whole_session"])),
            all(is.na(tables$influence$summary$full_mean[tables$influence$summary$comparison == "five_fold_heldout"])))
}

# Inputs: rule-comparison module, one rule definition and a membership choice.
# Returns saved-shaped panels with differences in pp, positions and seconds.
rule_comparison_fixture <- function(module, rule, alternate_membership = FALSE) {
  alternative <- rule$rule_version == "2"
  scale <- if (alternative) -2 else 1
  all_mice <- c("A", "B", "C", "D")
  mice <- if (alternate_membership) c("A", "B", "D") else c("A", "B", "C")
  labels <- data.frame(mouse = rep(all_mice, each = 3L), session = paste0(rep(all_mice, each = 3L), 1:3),
                       rule_id = rule$rule_id, rule_version = rule$rule_version,
                       label = rep(c("criterion-met", "criterion-unmet", "criterion-met"), 4L))
  if (alternative) {
    labels$label[labels$session %in% c("A1", "A2")] <- c("criterion-unmet", "criterion-met")
    labels$label[labels$session == "C3"] <- "unavailable"
  }
  outcome <- "post_first_correct_accuracy"
  choice_differences <- data.frame(mouse = mice, outcome = outcome, contrast = "average",
                                   difference_pp = scale * c(1, 3, 8))
  choice <- list(mouse_differences = choice_differences,
                 inference = module$infer_choice_differences(choice_differences, rule$rule_id, rule$rule_version))
  groups <- rbind(data.frame(mouse = mice, label = "criterion-met", n_sessions = 1L,
                             median_order = 30 + scale * c(1, 3, 8)),
                  data.frame(mouse = mice, label = "criterion-unmet", n_sessions = 1L, median_order = 30))
  order <- module$compare_session_order(groups)
  engagement_differences <- data.frame(mouse = mice, endpoint = "overall_median",
                                       difference_s = scale * c(.1, .3, .8))
  engagement <- list(mouse_differences = engagement_differences,
                     inference = module$engagement_cohort_inference(engagement_differences, "overall_median"))

  folds <- expand.grid(mouse = mice, fold = 1:10, portion = c("shared", "heldout"),
                       design = c("five_fold", "ten_fold", "chronological"), stringsAsFactors = FALSE)
  # Both rules have four five-fold and five ten-fold measurements per mouse.
  # Their five-fold intersections are different in shared and held-out slices.
  supported <- with(folds, {
    five_fold <- if (alternate_membership) {
      ifelse(mouse == "B" & portion == "heldout", fold %in% c(1:3, 5),
             ifelse((mouse == "B") == (portion == "shared"), fold %in% 2:5, fold %in% 1:4))
    } else {
      ifelse(mouse != "B" & portion == "shared", fold %in% 2:5, fold %in% 1:4)
    }
    ten_fold <- if (alternate_membership) fold %in% 2:6 else fold %in% 1:5
    ifelse(design == "five_fold", five_fold, ifelse(design == "ten_fold", ten_fold, fold == 1L))
  })
  folds <- folds[supported, ]
  folds$outcome <- outcome
  folds$contrast <- "average"
  folds$stratum <- "combined"
  folds$measure <- "choice_probability"
  folds$paired <- TRUE
  folds$difference_pp <- with(folds, scale * (fold + match(mouse, all_mice) * 4 +
                                               10 * (portion == "heldout")))
  keys <- c("design", "portion", "mouse", "outcome", "contrast", "stratum", "measure")
  mouse_differences <- stats::aggregate(folds["difference_pp"], folds[keys], mean)
  mouse_differences$paired <- TRUE
  split_inference <- module$infer_heldout_designs(mouse_differences, unique(folds[c("design", "portion")]),
                                                list(id = rule$rule_id, version = rule$rule_version))
  list(rule = rule, labels = labels, choice = choice, order = order, engagement = engagement,
       heldout = list(split = list(fold_differences = folds, mouse_differences = mouse_differences,
                                  inference = split_inference)))
}

# Input: repository R code directory. Checks equal-membership effects and
# hand-calculated matching within each portion, with 3/5, 5/10 and 1/1 minima.
test_rule_comparison <- function(rcode) {
  module <- new.env(parent = globalenv())
  source(file.path(rcode, "plot_tts_session_order.R"), local = module)
  source(file.path(rcode, "context_switch_engagement_summaries.R"), local = module)
  source(file.path(rcode, "context_switch_heldout_summaries.R"), local = module)
  implementation <- file.path(rcode, "context_switch_rule_comparison.R")
  if (!file.exists(implementation)) stop("Missing versioned context-switch rule comparison.")
  source(implementation, local = module)
  first <- module$tts_expanded_session_rules()[2L, ]
  second <- transform(first, rule_version = "2", spread_limit = 3.5)
  reference <- rule_comparison_fixture(module, first)
  alternative <- rule_comparison_fixture(module, second)
  unchanged <- module$compare_context_switch_rules(reference, alternative)
  effects <- unchanged$effect_comparison
  own <- subset(effects, endpoint == "post_first_correct_accuracy" & contrast == "average" & design == "whole_session")
  stopifnot(all(effects$support_basis == "own"), nrow(own) == 2L, all(own$n_paired == 3L),
            isTRUE(all.equal(own$mean_difference[match(c("1", "2"), own$rule_version)], c(4, -8))),
            any(unchanged$label_changes$alternative_label == "unavailable"),
            all(c("rule_id", "rule_version", "mouse", "label", "n_sessions") %in% names(unchanged$label_counts)))

  alternative <- rule_comparison_fixture(module, second, alternate_membership = TRUE)
  changed <- module$compare_context_switch_rules(reference, alternative)
  effects <- subset(changed$effect_comparison,
    endpoint == "post_first_correct_accuracy" & contrast == "average")
  five <- subset(effects, design == "five_fold" & support_basis == "matched")
  whole <- subset(effects, design == "whole_session" & support_basis == "matched")
  stopifnot(nrow(whole) == 2L, all(whole$n_paired == 2L),
            isTRUE(all.equal(whole$mean_difference[match(c("1", "2"), whole$rule_version)], c(2, -4))))
  for (portion in c("shared", "heldout")) {
    expected <- if (portion == "shared") c(7, 11) else c(17, 20)
    for (version in c("1", "2")) {
      differences <- if (version == "1") expected else -2 * expected
      observed <- five[five$portion == portion & five$rule_version == version, ]
      interval <- mean(differences) + c(-1, 1) * stats::qt(.975, 1) * stats::sd(differences) / sqrt(2)
      stopifnot(nrow(observed) == 1L, observed$n_paired == 2L, observed$mean_difference == mean(differences),
                isTRUE(all.equal(unname(c(observed$ci_lower, observed$ci_upper)), interval)))
    }
  }
  support <- subset(changed$matched_support, design == "five_fold" & endpoint == "post_first_correct_accuracy" &
                     contrast == "average")
  stopifnot(all(subset(support, mouse %in% c("A", "B"))$matched),
            all(!subset(support, mouse %in% c("C", "D"))$matched),
            subset(support, mouse == "A" & portion == "shared")$matched_fold_ids == "2;3;4",
            subset(support, mouse == "A" & portion == "heldout")$matched_fold_ids == "2;3;4",
            subset(support, mouse == "B" & portion == "heldout")$matched_fold_ids == "1;2;3",
            subset(support, mouse == "A" & portion == "shared")$reference_lost_fold_ids == "5",
            subset(support, mouse == "A" & portion == "heldout")$reference_lost_fold_ids == "1")
  ten <- subset(effects, design == "ten_fold" & support_basis == "matched")
  chron <- subset(effects, design == "chronological" & support_basis == "matched")
  stopifnot(nrow(ten) == 4L, all(ten$n_paired == 0L & is.na(ten$mean_difference)),
            nrow(chron) == 4L, all(chron$n_paired == 2L))
}

implementation <- "src/Rcode/context_switch_robustness.R"
if (!file.exists(implementation)) stop("Missing saved context-switch robustness implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source("src/Rcode/run_context_switch_heldout.R", local = module)
source("src/Rcode/plot_tts_session_order.R", local = module)
source(implementation, local = module)
test_robustness_influence(module)
test_robustness_membership(module)
test_robustness_support(module)
test_robustness_block_audit(module)
test_robustness_stability(module)
if (identical(Sys.getenv("RULE_COMPARISON_ONLY"), "true")) {
  test_rule_comparison("src/Rcode")
  quit(save = "no")
}
scratch <- tempfile("heldout robustness test ", tmpdir = "data")
dir.create(scratch)
scratch <- normalizePath(scratch)
tryCatch({
  test_versioned_robustness(module, scratch)
  fixture <- make_robustness_runner_fixture(module, scratch)
  test_robustness_runner(module, fixture, normalizePath(implementation), scratch)
  test_rule_comparison("src/Rcode")
}, finally = unlink(scratch, recursive = TRUE))
cat("All saved context-switch robustness tests passed.\n")
