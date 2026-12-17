# Test the sequence from supported session fractions to paired-mouse effects.

# Input: one canonical grid (27 cells) and dimensionless trial probabilities
# and sample size for one hypothetical session/portion. Returns its count
# cells, with all observations allocated to a single directional stratum.
heldout_summary_cells <- function(grid, persistence, accuracy, start, accuracy_has_four = TRUE) {
  p_blocks <- p_stays <- integer(4L)
  p_blocks[1L] <- start
  for (position in 1:4) {
    p_stays[position] <- round(p_blocks[position] * persistence[position])
    if (position < 4L) p_blocks[position + 1L] <- p_stays[position]
  }
  a_blocks <- c(rep(100L, 4L), 100L * accuracy_has_four)
  a_correct <- round(c(1, accuracy) * a_blocks)
  persistence_rows <- grid$outcome == "switch_persistence" & grid$stratum %in% c("combined", "L_to_R")
  accuracy_rows <- grid$outcome == "post_first_correct_accuracy" & grid$stratum %in% c("combined", "right")
  grid$blocks <- grid$successes <- 0L
  grid$blocks[persistence_rows] <- p_blocks[grid$position[persistence_rows]]
  grid$successes[persistence_rows] <- p_stays[grid$position[persistence_rows]]
  grid$blocks[accuracy_rows] <- a_blocks[grid$position[accuracy_rows] + 1L]
  grid$successes[accuracy_rows] <- a_correct[grid$position[accuracy_rows] + 1L]
  grid
}

# Input: sourced held-out module. Returns four synthetic mice with keyed
# complete split counts and labels. Mouse A has 0,0,0,20,20 pp in each of the
# first three held-out positions but complete support only in folds 1-3.
heldout_summary_fixture <- function(module) {
  roster <- data.frame(mouse = c(rep("A", 4L), rep(c("B", "C", "D"), each = 2L)),
                       session = c("A1", "A2", "A3", "A4", "B1", "B2", "C1", "C2", "D1", "D2"))
  split_plan <- data.frame(design = rep(c("five_fold", "ten_fold", "chronological"), c(5L, 10L, 1L)),
                           fold = c(1:5, 1:10, 1L))
  labels <- merge(roster, split_plan, by = NULL)
  labels$rule_id <- "fitted_primary"
  labels$rule_version <- "1"
  labels$label <- ifelse(labels$session %in% c("A1", "A2", "B1", "C1", "D1"),
                         "criterion-met", "criterion-unmet")
  labels$label[labels$design == "five_fold" & labels$fold == 5L & labels$session == "A1"] <- "criterion-unmet"
  labels$label[labels$session == "A4" |
                 (labels$design == "five_fold" & labels$session == "B1" & labels$fold > 2L) |
                 (labels$design == "ten_fold" & labels$session == "B1" & labels$fold > 4L) |
                 (labels$design == "ten_fold" & labels$session == "C1" & labels$fold > 5L)] <- "unavailable"
  labels$fit_status <- ifelse(labels$label == "unavailable", "insufficient_blocks", "ok")
  grid <- module$heldout_count_grid()
  count_keys <- c("mouse", "session", "design", "fold")
  counts <- lapply(seq_len(nrow(labels)), function(index) {
    row <- labels[index, ]
    met <- row$label == "criterion-met"
    lapply(c("shared", "heldout"), function(portion) {
      persistence <- rep(0.4 + met * c(A = 0, B = 0.05, C = 0.1, D = -0.1)[[row$mouse]], 4L)
      accuracy <- rep(0.5 + met * c(A = 0.10, B = 0.05, C = -0.02, D = 0.02)[[row$mouse]], 4L)
      start <- 100000000L
      if (row$design == "five_fold" && row$mouse == "A") {
        if (portion == "heldout" && row$fold >= 4L) {
          persistence <- c(rep(0.4 + 0.2 * met, 2L), 0.2 * met, 0.4)
        }
        if (portion == "heldout" && row$fold == 1L) {
          if (row$session == "A1") {
            start <- 10000000L
            persistence[1L] <- 0.2
          }
          if (row$session == "A2") persistence[1L] <- 0.6
        }
        if (portion == "shared" && met) {
          if (row$fold == 2L) start <- 0L
          persistence[1L] <- 0.4 + c(-8, 0, -14, -10, -12)[row$fold] / 100
        }
      }
      if (row$design == "chronological" && row$mouse == "B" && met && portion == "heldout") start <- 0L
      if (row$design == "chronological" && row$mouse == "D" && portion == "shared") {
        accuracy <- if (met) c(0.3, 0.2, 0.3, 0.3) else c(0.2, 0.1, 0.4, 0.4)
      }
      accuracy_has_four <- !(row$design == "ten_fold" && portion == "heldout")
      cbind(row[rep(1L, nrow(grid)), count_keys], portion = portion,
            heldout_summary_cells(grid, persistence, accuracy, start, accuracy_has_four))
    })
  })
  list(counts = do.call(rbind, unlist(counts, recursive = FALSE)), labels = labels, roster = roster)
}

# Inputs: data.frame from held-out summary plus design, portion, outcome,
# measure and stratum strings. Returns one cell family in input order.
heldout_summary_family <- function(table, design, portion, outcome = "switch_persistence",
                                   measure = "choice_probability", stratum = "combined") {
  keep <- table$design == design & table$portion == portion & table$outcome == outcome
  if ("measure" %in% names(table)) keep <- keep & table$measure == measure
  if ("stratum" %in% names(table)) keep <- keep & table$stratum == stratum
  table[keep, ]
}

# Inputs: results from summarize_heldout_choices(), with full-precision
# proportions and effects in percentage points. Returns NULL after checking
# within-fold pairing, equal session and fold weighting and sparse support.
test_heldout_mouse_summaries <- function(result) {
  fold <- heldout_summary_family(result$mouse_fold_means, "five_fold", "heldout")
  met <- subset(fold, mouse == "A" & fold == 1L & label == "criterion-met" & position == 1L)
  stopifnot(nrow(met) == 1L, isTRUE(all.equal(met$mean, 0.4)), met$n_sessions == 2L,
            setequal(strsplit(met$session_ids, ";", fixed = TRUE)[[1L]], c("A1", "A2")))
  pairs <- heldout_summary_family(result$fold_differences, "five_fold", "heldout")
  changed <- subset(pairs, mouse == "A" & fold == 5L & contrast == "choice_1")
  stopifnot(changed$paired, changed$session_ids_met == "A2",
            setequal(strsplit(changed$session_ids_unmet, ";", fixed = TRUE)[[1L]], c("A1", "A3")),
            isTRUE(all.equal(changed$difference_pp, 20)))
  unsupported <- subset(pairs, mouse == "A" & fold == 4L & contrast == "choice_4")
  stopifnot(nrow(unsupported) == 1L, !unsupported$paired, is.na(unsupported$difference_pp))
  unavailable <- subset(result$session_estimates, session == "A4")
  stopifnot(nrow(unavailable) > 0L, any(is.finite(unavailable$value)),
            all(unavailable$contribution_status != "contributing"))

  differences <- heldout_summary_family(result$mouse_differences, "five_fold", "heldout")
  a <- subset(differences, mouse == "A")
  positions <- a[match(paste0("choice_", 1:4), a$contrast), ]
  average <- subset(a, contrast == "average")
  stopifnot(isTRUE(all.equal(positions$difference_pp, c(8, 8, 8, 0))),
            isTRUE(all.equal(average$difference_pp, 0)), average$n_paired_folds == 3L,
            identical(average$fold_ids, "1;2;3"), identical(positions$n_paired_folds, c(5L, 5L, 5L, 3L)))
  shared <- heldout_summary_family(result$mouse_differences, "five_fold", "shared")
  a_shared <- subset(shared, mouse == "A" & contrast == "choice_1")
  stopifnot(isTRUE(all.equal(a_shared$difference_pp, -11)), identical(a_shared$fold_ids, "1;3;4;5"))
  b <- subset(differences, mouse == "B" & contrast == "choice_1")
  stopifnot(b$n_paired_folds == 2L, is.na(b$difference_pp), nzchar(b$reason))
  ten <- heldout_summary_family(result$mouse_differences, "ten_fold", "heldout")
  four <- subset(ten, mouse == "B" & contrast == "choice_1")
  five <- subset(ten, mouse == "C" & contrast == "choice_1")
  stopifnot(four$n_paired_folds == 4L, is.na(four$difference_pp),
            five$n_paired_folds == 5L, is.finite(five$difference_pp), identical(five$fold_ids, "1;2;3;4;5"))
  first <- heldout_summary_family(result$mouse_differences, "chronological", "shared")
  second <- heldout_summary_family(result$mouse_differences, "chronological", "heldout")
  b_first <- subset(first, mouse == "B" & contrast == "choice_1")
  b_second <- subset(second, mouse == "B" & contrast == "choice_1")
  stopifnot(b_first$n_paired_folds == 1L, is.finite(b_first$difference_pp),
            b_second$n_paired_folds == 0L, is.na(b_second$difference_pp),
            !setequal(subset(first, contrast == "choice_1" & is.finite(difference_pp))$mouse,
                      subset(second, contrast == "choice_1" & is.finite(difference_pp))$mouse))
  retention <- heldout_summary_family(result$session_estimates, "five_fold", "heldout", measure = "retention")
  zero <- subset(retention, session == "A3" & fold == 4L & position == 4L)
  stopifnot(zero$value == 0, zero$starting_blocks > 0L, zero$remaining_blocks == 0L)
  accuracy <- heldout_summary_family(result$session_estimates, "ten_fold", "heldout", "post_first_correct_accuracy")
  stopifnot(all(is.na(subset(accuracy, position == 4L)$value)), all(subset(accuracy, position == 0L)$value == 1))

  # Final group curves for one mouse use the same paired folds for both arms.
  mouse <- heldout_summary_family(result$mouse_estimates, "five_fold", "heldout")
  a_at_four <- subset(mouse, mouse == "A" & position == 4L)
  stopifnot(nrow(a_at_four) == 2L, all(a_at_four$mean == 0.4),
            all(a_at_four$n_paired_folds == 3L), all(a_at_four$fold_ids == "1;2;3"))
}

# Inputs: summaries and fixture after an RDS round trip, and the source
# environment. Returns NULL after checking inference, missing families, a
# near-zero tie, and numeric parity with the whole-session RDS entry point.
test_heldout_inference <- function(module, result, fixture, path) {
  inference <- result$inference
  keys <- c("design", "portion", "outcome", "contrast")
  stopifnot(nrow(inference) == 60L, !anyDuplicated(inference[keys]), all(inference$family_size == 5L),
            all(table(inference$design, inference$portion) == 10L))
  accuracy <- heldout_summary_family(inference, "ten_fold", "heldout", "post_first_correct_accuracy")
  empty <- subset(accuracy, contrast %in% c("choice_4", "average"))
  stopifnot(nrow(empty) == 2L, all(empty$n_paired == 0L), all(is.na(empty$p_t_raw)),
            all(is.na(empty$p_wilcoxon_raw)), all(is.na(empty$mean_pp)))
  for (rows in split(seq_len(nrow(inference)), inference[keys[1:3]])) {
    family <- inference[rows, ]
    for (method in c("t", "wilcoxon")) {
      raw <- family[[paste0("p_", method, "_raw")]]
      for (correction in c("holm", "bonferroni")) {
        adjusted <- family[[paste0("p_", method, "_", correction)]]
        stopifnot(isTRUE(all.equal(adjusted, stats::p.adjust(raw, method = correction, n = 5L))))
      }
    }
  }
  persistence <- heldout_summary_family(inference, "five_fold", "heldout")
  first <- subset(persistence, contrast == "choice_1")
  d <- c(8, 10, -10)
  test <- stats::t.test(d)
  stopifnot(first$n_paired == length(d), isTRUE(all.equal(first$mean_pp, mean(d))),
            isTRUE(all.equal(first$sd_pp, stats::sd(d))),
            isTRUE(all.equal(first$d_z, mean(d) / stats::sd(d))),
            isTRUE(all.equal(first$p_t_raw, test$p.value)),
            isTRUE(all.equal(c(first$ci_lower_pp, first$ci_upper_pp), as.numeric(test$conf.int))))
  chrono_accuracy <- heldout_summary_family(result$mouse_differences, "chronological", "shared",
                                            "post_first_correct_accuracy")
  tiny <- subset(chrono_accuracy, mouse == "D" & contrast == "average")
  roundoff <- subset(heldout_summary_family(inference, "chronological", "shared", "post_first_correct_accuracy"),
                     contrast == "average")
  stopifnot(nrow(tiny) == 1L, tiny$difference_pp != 0, abs(tiny$difference_pp) < 1e-12,
            roundoff$n_ties == 1L, roundoff$n_paired == 4L, roundoff$n_ranked == 3L)

  counts <- subset(fixture$counts, design == "chronological" & portion == "shared")
  labels <- subset(fixture$labels, design == "chronological")
  whole <- module$summarize_context_switch_choices(counts[setdiff(names(counts), c("design", "fold", "portion"))],
                                                    labels, fixture$roster)
  module$save_choice_mouse_estimates(whole$mouse_estimates, path)
  direct <- module$infer_context_switch_choices(path)
  chrono <- subset(inference, design == "chronological" & portion == "shared")
  index <- match(paste(direct$inference$outcome, direct$inference$contrast), paste(chrono$outcome, chrono$contrast))
  fields <- names(direct$inference)
  stopifnot(isTRUE(all.equal(as.list(chrono[index, fields]), as.list(direct$inference), tolerance = 1e-12)))
  cohort <- heldout_summary_family(result$cohort_estimates, "chronological", "shared")
  paired <- subset(whole$cohort_estimates, stratum == "combined" & measure == "choice_probability" &
                     outcome == "switch_persistence")
  index <- match(paste(paired$label, paired$position), paste(cohort$label, cohort$position))
  fields <- c("mean", "sd", "n_mice", "mice")
  stopifnot(isTRUE(all.equal(as.list(cohort[index, fields]), as.list(paired[fields]), tolerance = 1e-12)))
}

# Inputs: fixture and source environment. Returns NULL after removing the
# third complete fold for mouse A while preserving early-choice coverage.
test_heldout_average_coverage <- function(module, fixture) {
  counts <- subset(fixture$counts, mouse == "A")
  remove <- with(counts, design == "five_fold" & portion == "heldout" & fold == 3L &
                   session == "A3" & outcome == "switch_persistence" & position == 4L)
  counts[remove, c("successes", "blocks")] <- 0L
  result <- module$summarize_heldout_choices(counts, subset(fixture$labels, mouse == "A"),
                                            subset(fixture$roster, mouse == "A"))
  d <- heldout_summary_family(result$mouse_differences, "five_fold", "heldout")
  early <- subset(d, contrast %in% paste0("choice_", 1:3))
  sparse <- subset(d, contrast %in% c("choice_4", "average"))
  stopifnot(nrow(early) == 3L, all(is.finite(early$difference_pp)), all(early$n_paired_folds == 5L),
            nrow(sparse) == 2L, all(is.na(sparse$difference_pp)), all(sparse$n_paired_folds == 2L))
}

# Inputs: held-out module and synthetic fixture. Checks alternative labels
# across both portions and distinguishes unverified counts from a verified zero.
test_heldout_versioned_partial_summary <- function(module, fixture) {
  rule <- transform(module$tts_expanded_session_rules()[2L, ], rule_version = "2", spread_limit = 3.5)
  labels <- transform(fixture$labels, rule_id = rule$rule_id, rule_version = rule$rule_version)
  labels$label[labels$session == "A1" & labels$design == "chronological"] <- "criterion-unmet"
  labels$label[labels$session == "B1"] <- "unavailable"
  counts <- fixture$counts
  unknown <- counts$session == "A1" & counts$outcome == "switch_persistence"
  counts[unknown, c("successes", "blocks")] <- NA_integer_
  counts$unavailable_reason <- ifelse(unknown, "missing_persistence_detail", "")
  result <- module$summarize_heldout_choices(counts, labels, fixture$roster, rule = rule)
  session <- subset(result$session_estimates, design == "chronological" & session == "A1" &
                    position == 1L & measure == "choice_probability")
  absent <- subset(session, outcome == "switch_persistence" & stratum == "combined")
  zero <- subset(session, outcome == "post_first_correct_accuracy" & stratum == "left")
  usable <- subset(session, outcome == "post_first_correct_accuracy" & stratum == "combined")
  stopifnot(nrow(absent) == 2L, all(absent$label == "criterion-unmet"),
            all(is.na(absent$blocks) & is.na(absent$successes) & is.na(absent$value)),
            all(absent$unavailable_reason == "missing_persistence_detail"),
            nrow(zero) == 2L, all(zero$blocks == 0L & zero$successes == 0L & is.na(zero$value)),
            all(usable$label == "criterion-unmet"), all(is.finite(usable$value)),
            setequal(usable$portion, c("shared", "heldout")),
            nrow(result$inference) == 60L, all(result$inference$rule_version == "2"),
            all(result$inference$family_size == 5L))
  groups <- subset(result$mouse_estimates, design == "chronological" & mouse == "B" &
                   outcome == "post_first_correct_accuracy" & measure == "choice_probability" & position == 1L)
  stopifnot(nrow(groups) == 4L, all(!groups$paired),
            all(is.finite(groups$mean[groups$label == "criterion-unmet"])),
            all(is.na(groups$mean[groups$label == "criterion-met"])))
}

implementation <- "src/Rcode/context_switch_heldout_summaries.R"
if (!file.exists(implementation)) stop("Missing held-out choice summary implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source("src/Rcode/context_switch_heldout_blocks.R", local = module)
source(implementation, local = module)
fixture <- heldout_summary_fixture(module)
scratch <- tempfile("heldout_choice_summaries_", tmpdir = "data", fileext = ".rds")
tryCatch({
  saveRDS(fixture, scratch)
  fixture <- readRDS(scratch)
  test_heldout_versioned_partial_summary(module, fixture)
  result <- module$summarize_heldout_choices(fixture$counts, fixture$labels, fixture$roster)
  test_heldout_mouse_summaries(result)
  test_heldout_inference(module, result, fixture, scratch)
  test_heldout_average_coverage(module, fixture)
}, finally = unlink(scratch))
cat("All held-out choice summary tests passed.\n")
