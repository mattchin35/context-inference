# Test equal-session and paired-mouse summaries and the lossless sign test.

# Input: none. Returns a synthetic cohort with two mice and five sessions.
# Counts and choice positions are integers. Both outcome populations are separate.
make_choice_summary_fixture <- function() {
  roster <- data.frame(mouse = c("A", "A", "A", "B", "B"), session = paste0("session-", 1:5))
  labels <- transform(roster, rule_id = "fitted_primary", rule_version = "1",
                      label = c("criterion-met", "criterion-met", "criterion-unmet",
                                "criterion-met", "criterion-unmet"))
  starts <- rbind(c(10, 5, 2, 1), c(2, 2, 2, 1), c(4, 1, 0, 0), c(2, 1, 1, 1), c(4, 3, 2, 1))
  stay <- rbind(c(5, 2, 1, 0), c(2, 2, 1, 1), c(1, 0, 0, 0), c(1, 1, 1, 0), c(3, 2, 1, 0))
  counts <- do.call(rbind, lapply(seq_len(nrow(roster)), function(index) {
    p <- data.frame(outcome = "switch_persistence", position = 1:4,
                    successes = stay[index, ], blocks = starts[index, ])
    a <- data.frame(outcome = "post_first_correct_accuracy", position = 0:4,
                    successes = c(2, 1, 1, 0, 1), blocks = c(2, 2, 1, 1, 1))
    cbind(roster[rep(index, 9L), ], rbind(p, a), stratum = "combined",
          source_status = "summary", reason = "")
  }))
  list(roster = roster, labels = labels, counts = counts)
}

# Args: expression expected to fail and a regex. Returns NULL after assertion.
expect_choice_summary_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
}

# Args: sourced module. Returns NULL. Verify means/SDs/coverage and lossless
# pilot/cohort-ready summaries using distinct conditional and retention support.
test_hand_calculated_choice_summaries <- function(module) {
  f <- make_choice_summary_fixture()
  summary <- module$summarize_context_switch_choices(f$counts, f$labels, f$roster)
  mouse <- subset(summary$mouse_estimates, outcome == "switch_persistence")
  cohort <- subset(summary$cohort_estimates, outcome == "switch_persistence")
  met <- subset(mouse, mouse == "A" & label == "criterion-met" &
                  measure == "choice_probability" & position == 1)
  stopifnot(nrow(met) == 1L, met$mean == .75, isTRUE(all.equal(met$sd, sqrt(.125))),
            met$n_sessions == 2L, met$blocks == 12L)
  stopifnot(isTRUE(all.equal(subset(cohort, label == "criterion-met" &
    measure == "choice_probability" & position == 1)$mean, .625)))
  at_four <- subset(mouse, mouse == "A" & position == 4)
  stopifnot(subset(at_four, label == "criterion-met" & measure == "choice_probability")$mean == .5,
    is.na(subset(at_four, label == "criterion-unmet" & measure == "choice_probability")$mean),
    subset(at_four, label == "criterion-unmet" & measure == "retention")$mean == 0,
    subset(at_four, label == "criterion-unmet" & measure == "retention")$starting_blocks == 4L,
    subset(at_four, label == "criterion-unmet" & measure == "retention")$remaining_blocks == 0L)
  stopifnot(all(subset(cohort, position == 4 & measure == "choice_probability")$n_mice == 1L),
            all(subset(cohort, position == 4 & measure == "retention")$n_mice == 2L),
            all(is.na(subset(cohort, position == 4 & measure == "choice_probability")$sd)))
  expect_choice_summary_error(module$summarize_context_switch_choices(f$counts, f$labels[-1, ], f$roster), "label")
  expect_choice_summary_error(module$summarize_context_switch_choices(f$counts, rbind(f$labels, f$labels[1, ]),
                                                                      f$roster), "label")
  pilot <- module$summarize_context_switch_choices(subset(f$counts, session == "session-1"), f$labels, f$roster[1, ])
  stopifnot(all(pilot$cohort_estimates$n_mice == 0L), all(is.na(pilot$cohort_estimates$mean)),
            any(is.finite(pilot$mouse_estimates$mean)))
  summary
}

# Args: module and path to writable RDS, plus calculation fixture. Returns NULL
# after testing actual RDS round trip and the complete-mouse four-choice average.
test_choice_inference <- function(module, path, summary) {
  module$save_choice_mouse_estimates(summary$mouse_estimates, path)
  stopifnot(identical(summary$mouse_estimates, readRDS(path)))
  result <- module$infer_context_switch_choices(path)
  inference <- result$inference
  stopifnot(nrow(inference) == 10L, !anyDuplicated(inference[c("outcome", "contrast")]))
  average <- subset(inference, outcome == "switch_persistence" & contrast == "average")
  stopifnot(average$n_paired == 1L, isTRUE(all.equal(average$mean_pp, mean(c(-25, 100/3, 50, 0)))),
            is.na(average$ci_lower_pp), is.na(average$d_z))
  first <- subset(inference, outcome == "switch_persistence" & contrast == "choice_1")
  stopifnot(first$n_paired == 2L, first$n_positive == 1L, first$n_negative == 1L,
            first$p_raw == 1, isTRUE(all.equal(first$mean_pp, 12.5)),
            isTRUE(all.equal(first$d_z, mean(c(50, -25)) / sd(c(50, -25)))),
            isTRUE(all.equal(first$ci_upper_pp, 12.5 + qt(.975, 1) * sd(c(50, -25)) / sqrt(2))))
  zero <- subset(inference, outcome == "post_first_correct_accuracy")
  stopifnot(all(zero$n_ties == 2L), all(zero$n_effective == 0L), all(is.na(zero$p_raw)))

  # The first sign is just above 1e-12 and is lost on default CSV round trip.
  mouse <- expand.grid(mouse = paste0("mouse-", 1:5), position = 1:4,
    label = c("criterion-met", "criterion-unmet"), outcome = "switch_persistence",
    stratum = "combined", measure = "choice_probability", rule_id = "fitted_primary",
    rule_version = "1", stringsAsFactors = FALSE)
  offsets <- c(91, 91, 90, -91, -90) * 2^-53
  mouse$mean <- 0.5 + ifelse(mouse$label == "criterion-met", offsets[match(mouse$mouse, paste0("mouse-", 1:5))], 0)
  mouse$n_sessions <- 1L
  mouse$blocks <- 1L
  module$save_choice_mouse_estimates(mouse, path)
  stopifnot(identical(mouse, readRDS(path)))
  after <- subset(module$infer_context_switch_choices(path)$inference, outcome == "switch_persistence")
  stopifnot(all(after$n_positive == 2L), all(after$n_negative == 1L), all(after$n_ties == 2L))
  formula <- module$summarize_choice_difference
  ties <- formula(c(1e-12, -1e-12, 0))
  stopifnot(ties$n_ties == 3L, is.na(ties$p_raw),
            formula(rep(1, 5))$p_raw == 0.0625, is.na(formula(rep(1, 5))$d_z),
            formula(numeric())$n_paired == 0L)
  untested <- module$adjust_choice_pvalues(c(0.01, 0.04, NA, 0.2, 0.3))
  stopifnot(isTRUE(all.equal(untested, c(.05, .16, NA, .60, .60))))

  # A tiny nonzero average from offsetting positions is a tie as computed,
  # with its original magnitude intact. Other outcomes have separate families.
  met_rows <- mouse$label == "criterion-met"
  mouse$mean[met_rows] <- c(.75, .25 + 2^-51, .5, .5)[mouse$position[met_rows]]
  accuracy <- transform(mouse, outcome = "post_first_correct_accuracy", mean = .5)
  module$save_choice_mouse_estimates(rbind(mouse, accuracy), path)
  first_family <- module$infer_context_switch_choices(path)$inference
  average_ties <- subset(first_family, outcome == "switch_persistence" & contrast == "average")
  expected <- mean(100 * (c(.75, .25 + 2^-51, .5, .5) - .5))
  stopifnot(expected != 0, abs(expected) < 1e-12, average_ties$n_ties == 5L,
            average_ties$mean_pp == expected, is.na(average_ties$p_raw))
  accuracy$mean[met_rows] <- .75
  module$save_choice_mouse_estimates(rbind(mouse, accuracy), path)
  second_family <- module$infer_context_switch_choices(path)$inference
  stopifnot(identical(subset(first_family, outcome == "switch_persistence"),
                      subset(second_family, outcome == "switch_persistence")),
            all(subset(second_family, outcome == "post_first_correct_accuracy")$p_holm == .3125))
}

implementation <- "src/Rcode/context_switch_choice_summaries.R"
if (!file.exists(implementation)) stop("Missing choice summary and inference implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
scratch <- tempfile("context_switch_estimates_", tmpdir = "data", fileext = ".rds")
tryCatch(test_choice_inference(module, scratch, test_hand_calculated_choice_summaries(module)),
         finally = unlink(scratch))
cat("All choice summary and preliminary inference tests passed.\n")
