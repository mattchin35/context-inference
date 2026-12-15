# Test equal-session summaries and paired inference from lossless mouse estimates.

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

# Input: sourced choice module. Returns NULL after checking the same paired
# inference calculation on differences in any consistent physical unit.
test_shared_paired_inference <- function(module) {
  summarize <- module$summarize_paired_inference
  D <- c(-1, 0, 2, 2, 4)
  hand <- summarize(D, zero_tolerance = 0)
  margin <- stats::qt(0.975, df = 4) * sqrt(3.8 / 5)
  stopifnot(hand$n_paired == 5L, hand$n_positive == 3L, hand$n_negative == 1L, hand$n_ties == 1L,
            hand$n_effective == 4L, hand$n_ranked == 4L, hand$wilcoxon_v == 9, hand$t_df == 4,
            isTRUE(all.equal(hand$mean_difference, 1.4)), isTRUE(all.equal(hand$sd_difference, sqrt(3.8))),
            isTRUE(all.equal(hand$d_z, 1.4 / sqrt(3.8))),
            isTRUE(all.equal(hand$t_statistic, 1.4 / sqrt(3.8 / 5))),
            isTRUE(all.equal(c(hand$ci_lower, hand$ci_upper), 1.4 + c(-margin, margin))),
            isTRUE(all.equal(hand$p_t_raw, 0.183566860055277, tolerance = 1e-12)),
            hand$p_wilcoxon_raw == 0.25, isTRUE(all.equal(hand$p_sign_raw, 0.625, tolerance = 1e-14)),
            identical(hand$t_reason, ""), identical(hand$wilcoxon_reason, ""))

  no_pairs <- summarize(numeric(), zero_tolerance = 0)
  stopifnot(no_pairs$n_paired == 0L, no_pairs$n_ranked == 0L, no_pairs$n_effective == 0L,
            all(is.na(c(no_pairs$mean_difference, no_pairs$sd_difference, no_pairs$d_z,
                        no_pairs$ci_lower, no_pairs$ci_upper, no_pairs$t_statistic, no_pairs$wilcoxon_v,
                        no_pairs$p_t_raw, no_pairs$p_wilcoxon_raw, no_pairs$p_sign_raw))),
            nzchar(no_pairs$t_reason), nzchar(no_pairs$wilcoxon_reason))
  one <- summarize(-2, zero_tolerance = 0)
  stopifnot(one$mean_difference == -2, one$n_paired == 1L, one$n_ranked == 1L,
            one$wilcoxon_v == 0, one$p_wilcoxon_raw == 1, one$p_sign_raw == 1,
            all(is.na(c(one$sd_difference, one$d_z, one$ci_lower, one$ci_upper, one$t_statistic, one$p_t_raw))),
            nzchar(one$t_reason), identical(one$wilcoxon_reason, ""))
  zero <- summarize(rep(0, 5), zero_tolerance = 0)
  stopifnot(zero$n_paired == 5L, zero$n_ties == 5L, zero$n_ranked == 0L, zero$n_effective == 0L,
            zero$mean_difference == 0, zero$sd_difference == 0,
            all(is.na(c(zero$p_t_raw, zero$p_wilcoxon_raw, zero$p_sign_raw, zero$wilcoxon_v, zero$d_z))),
            nzchar(zero$t_reason), nzchar(zero$wilcoxon_reason))
  constant <- summarize(rep(2, 5), zero_tolerance = 0)
  stopifnot(constant$mean_difference == 2, constant$sd_difference == 0, constant$n_ranked == 5L,
            constant$wilcoxon_v == 15, constant$p_wilcoxon_raw == 0.0625, constant$p_sign_raw == 0.0625,
            all(is.na(c(constant$t_statistic, constant$p_t_raw, constant$d_z, constant$ci_lower, constant$ci_upper))),
            nzchar(constant$t_reason), identical(constant$wilcoxon_reason, ""))

  almost <- c(1, 1 + .Machine$double.eps)
  essentially_constant <- summarize(almost, zero_tolerance = 0)
  stopifnot(identical(essentially_constant$t_reason, "essentially_constant"),
            essentially_constant$mean_difference == mean(almost), essentially_constant$sd_difference == stats::sd(almost),
            is.finite(essentially_constant$d_z), essentially_constant$d_z == mean(almost) / stats::sd(almost),
            all(is.na(c(essentially_constant$t_statistic, essentially_constant$p_t_raw,
                        essentially_constant$ci_lower, essentially_constant$ci_upper))),
            essentially_constant$n_ranked == 2L, essentially_constant$wilcoxon_v == 3,
            essentially_constant$p_wilcoxon_raw == 0.5, essentially_constant$p_sign_raw == 0.5)

  # The tiny nonzero values just outside the choice tolerance remain rankable.
  tolerance <- 1e-12
  inside <- tolerance * (1 - 4 * .Machine$double.eps)
  outside <- tolerance * (1 + 4 * .Machine$double.eps)
  mixed <- c(-outside, -tolerance, -inside, 0, inside, tolerance, outside, -2, 3)
  actual <- summarize(mixed, zero_tolerance = tolerance)
  direct_t <- stats::t.test(mixed, alternative = "two.sided")
  direct_rank <- stats::wilcox.test(c(-outside, outside, -2, 3), alternative = "two.sided", exact = TRUE)
  stopifnot(actual$n_paired == 9L, actual$t_df == 8, actual$n_ranked == 4L, actual$n_ties == 5L,
            actual$n_positive == 2L, actual$n_negative == 2L, actual$wilcoxon_v == 5.5,
            actual$mean_difference == mean(mixed), actual$p_t_raw == direct_t$p.value,
            actual$p_wilcoxon_raw == direct_rank$p.value, actual$p_sign_raw == 1)
}

# Input: none. Returns two five-mouse, four-position paired probability tables
# with a constant t-test contrast and different complete-mouse coverage.
make_choice_pvalue_fixture <- function() {
  contrasts <- list(
    switch_persistence = cbind(c(-1, 0, 2, 2, 4), c(2, 4, 6, 8, 10), rep(2, 5), c(NA, NA, 1, -2, 3)),
    post_first_correct_accuracy = cbind(c(-5, -6, -7, -8, -9), c(-2, 1, 4, -3, 3), c(2, 3, 1, 1, -1), c(0, 0, 0, 0, 0))
  )
  estimates <- expand.grid(mouse = paste0("mouse-", 1:5), position = 1:4,
                           label = c("criterion-met", "criterion-unmet"), outcome = names(contrasts),
                           stringsAsFactors = FALSE)
  estimates$stratum <- "combined"
  estimates$measure <- "choice_probability"
  estimates$rule_id <- "fitted_primary"
  estimates$rule_version <- "1"
  estimates$mean <- 0.5
  for (outcome in names(contrasts)) {
    met <- estimates$outcome == outcome & estimates$label == "criterion-met"
    mice <- match(estimates$mouse[met], paste0("mouse-", 1:5))
    estimates$mean[met] <- 0.5 + contrasts[[outcome]][cbind(mice, estimates$position[met])] / 100
  }
  estimates
}

# Inputs: choice module and scratch RDS path. Returns NULL after testing six
# p-value columns and retaining the original sign columns. Effects are in pp.
test_choice_paired_families <- function(module, path) {
  raw <- c(0.01, 0.04, NA, 0.2, 0.3)
  stopifnot(isTRUE(all.equal(module$adjust_choice_pvalues(raw), c(.05, .16, NA, .60, .60))),
            isTRUE(all.equal(module$adjust_choice_pvalues(raw, method = "bonferroni"), c(.05, .20, NA, 1, 1))))
  estimates <- make_choice_pvalue_fixture()
  module$save_choice_mouse_estimates(estimates, path)
  result <- module$infer_context_switch_choices(path)
  table <- result$inference
  planned <- c(paste0("choice_", 1:4), "average")
  required <- c("p_raw", "p_holm", "t_statistic", "t_df", "wilcoxon_v", "n_ranked", "family_size",
                "t_reason", "wilcoxon_reason", "p_t_raw", "p_t_holm", "p_t_bonferroni",
                "p_wilcoxon_raw", "p_wilcoxon_holm", "p_wilcoxon_bonferroni")
  stopifnot(nrow(table) == 10L, all(required %in% names(table)), all(table$family_size == 5L),
            setequal(table$outcome, unique(estimates$outcome)), !anyDuplicated(table[c("outcome", "contrast")]))
  for (outcome in unique(estimates$outcome)) {
    family <- table[table$outcome == outcome, ]
    family <- family[match(planned, family$contrast), ]
    for (index in seq_len(nrow(family))) {
      rows <- result$mouse_differences
      D <- rows$difference_pp[rows$outcome == outcome & rows$contrast == family$contrast[index]]
      ranked <- D[abs(D) > 1e-12]
      direct_t <- if (length(D) > 1L && stats::sd(D) > 0) stats::t.test(D)$p.value else NA_real_
      direct_rank <- if (length(ranked)) stats::wilcox.test(ranked, exact = TRUE)$p.value else NA_real_
      direct_sign <- if (length(ranked)) stats::binom.test(sum(ranked > 0), length(ranked))$p.value else NA_real_
      stopifnot(isTRUE(all.equal(family$p_t_raw[index], direct_t)),
                isTRUE(all.equal(family$p_wilcoxon_raw[index], direct_rank)),
                isTRUE(all.equal(family$p_raw[index], direct_sign)))
    }
    stopifnot(isTRUE(all.equal(family$p_holm, stats::p.adjust(family$p_raw, method = "holm", n = 5L))))
    for (method in c("t", "wilcoxon")) {
      raw_method <- family[[paste0("p_", method, "_raw")]]
      for (adjustment in c("holm", "bonferroni")) {
        adjusted <- family[[paste0("p_", method, "_", adjustment)]]
        stopifnot(isTRUE(all.equal(adjusted, stats::p.adjust(raw_method, method = adjustment, n = 5L))))
      }
    }
  }
  persistence <- subset(table, outcome == "switch_persistence")
  constant <- subset(persistence, contrast == "choice_3")
  stopifnot(constant$n_paired == 5L, constant$n_ranked == 5L, is.na(constant$p_t_holm),
            constant$p_wilcoxon_raw == .0625, nzchar(constant$t_reason),
            subset(persistence, contrast == "average")$n_paired == 3L)

  # An essentially constant contrast propagates missing t but finite exact tests
  # through inference publication; the input mean uses its full binary precision.
  close <- estimates[estimates$mouse %in% c("mouse-1", "mouse-2"), ]
  close$mean <- ifelse(close$label == "criterion-met", 0.01 + (close$mouse == "mouse-2") * 2^-59, 0)
  module$save_choice_mouse_estimates(close, path)
  near <- module$infer_context_switch_choices(path)$inference
  stopifnot(all(near$t_reason == "essentially_constant"), all(near$sd_pp > 0), all(is.finite(near$d_z)),
            all(is.na(near$p_t_raw) & is.na(near$p_t_holm) & is.na(near$p_t_bonferroni)),
            all(is.na(near$ci_lower_pp) & is.na(near$ci_upper_pp)),
            all(near$p_raw == 0.5 & near$p_wilcoxon_raw == 0.5))

  # The within-mouse four-choice average can be nonzero yet have no ranked mice.
  estimates$mean <- 0.5
  met <- estimates$label == "criterion-met" & estimates$outcome == "switch_persistence"
  estimates$mean[met] <- c(.75, .25 + 2^-51, .5, .5)[estimates$position[met]]
  module$save_choice_mouse_estimates(estimates, path)
  cancelled <- subset(module$infer_context_switch_choices(path)$inference,
                      outcome == "switch_persistence" & contrast == "average")
  stopifnot(cancelled$n_paired == 5L, cancelled$mean_pp != 0, abs(cancelled$mean_pp) < 1e-12,
            cancelled$n_ranked == 0L, is.na(cancelled$wilcoxon_v),
            is.na(cancelled$p_wilcoxon_raw), is.na(cancelled$p_wilcoxon_holm),
            is.na(cancelled$p_wilcoxon_bonferroni), nzchar(cancelled$wilcoxon_reason))
}

implementation <- "src/Rcode/context_switch_choice_summaries.R"
if (!file.exists(implementation)) stop("Missing choice summary and inference implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
scratch <- tempfile("context_switch_estimates_", tmpdir = "data", fileext = ".rds")
tryCatch({
  test_choice_inference(module, scratch, test_hand_calculated_choice_summaries(module))
  if (!exists("summarize_paired_inference", envir = module, mode = "function", inherits = FALSE)) {
    stop("Missing shared paired-inference calculation: summarize_paired_inference", call. = FALSE)
  }
  test_shared_paired_inference(module)
  test_choice_paired_families(module, scratch)
}, finally = unlink(scratch))
cat("All choice summary and preliminary inference tests passed.\n")
