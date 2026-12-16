# Args: one row of synthetic session inputs (counts are unitless; each named
# latency is in seconds). Returns the three tables from an E1 session result.
engagement_session_result <- function(row) {
  selection <- c("all_choices", "first_choice", "first_correct", "after_first_correct",
                 "after_reward", "after_omission", "after_incorrect", "side_switch", "side_repeat")
  n_timed <- c(row$n_all, !is.na(row$first_correct), !is.na(row$first_correct), 0L,
               row$n_reward, row$n_omission, !is.na(row$after_incorrect), 0L, 0L)
  median_s <- c(row$overall, row$first_correct, row$first_correct, NA_real_,
                row$after_reward, row$after_omission, row$after_incorrect, NA_real_, NA_real_)
  iqr_s <- c(row$n_all, rep(0, 8L)) / 2
  iqr_s[n_timed < 2L] <- NA_real_
  owner <- row[c("mouse", "session")]
  attempts <- row$n_all + row$n_manual
  list(
    session_selections = data.frame(mouse = row$mouse, session = row$session, selection = selection, n_timed = n_timed,
                                    median_s = median_s, iqr_s = iqr_s),
    session_counts = data.frame(owner, n_attempts = attempts, n_uncoded = 0L,
                                n_no_choice = row$n_manual, n_incomplete = 0L,
                                n_manual_reward = row$n_manual, manual_reward_denominator = attempts,
                                manual_reward_fraction = row$n_manual / attempts,
                                post_omission_minus_reward_s = row$after_omission - row$after_reward,
                                n_post_omission = row$n_omission, n_post_reward = row$n_reward),
    trial_flags = data.frame(mouse = character(), session = character(), cur_trial = integer(), reason = character())
  )
}

# Args: none. Returns E1-shaped results and verified labels with unequal counts,
# a singleton IQR, a missing contrast component and one met-only mouse.
engagement_cohort_fixture <- function() {
  mouse <- rep(sprintf("CT%03d", 901:907), c(4, 2, 2, 2, 2, 2, 1))
  met <- c(TRUE, TRUE, TRUE, FALSE, rep(c(TRUE, FALSE), 5L), TRUE)
  rows <- data.frame(
    mouse = mouse, session = paste0(mouse, "_2026-06-09_1438", seq_along(mouse) + 40L),
    label = ifelse(met, "criterion-met", "criterion-unmet"),
    n_all = c(1, 4, 9, 5, 4, 5, 5, 5, 6, 5, 7, 5, 8, 5, 10),
    overall = c(8, 10, 12, 8, 10, 8, 6, 8, 12, 8, 8, 8, 1e-12, 0, 40),
    first_correct = c(rep(NA_real_, 14L), 2),
    after_reward = c(NA, 4, 6, 4, 6, 4, 6, 4, 6, 4, 6, 4, 7, 4, 4),
    after_omission = c(NA, NA, 8, 5, 7, 5, 7, 5, 7, 5, 7, 5, 8, 5, 5),
    after_incorrect = c(NA, rep(3, 14L)),
    n_reward = c(0L, 1L, 3L, rep(1L, 12L)),
    n_omission = c(0L, 0L, 2L, rep(1L, 12L)),
    n_manual = c(2L, rep(0L, 14L))
  )
  list(results = lapply(seq_len(nrow(rows)), function(i) engagement_session_result(rows[i, ])),
       labels = rows[rev(seq_len(nrow(rows))), c("mouse", "session", "label")])
}

# Args: arbitrary data.frame and a logical row mask of the same length. Returns
# its unique matching row or fails if the cohort output omitted or repeated it.
engagement_only_row <- function(table, keep) {
  rows <- table[which(keep), , drop = FALSE]
  stopifnot(nrow(rows) == 1L)
  rows
}

# Args: E2 result and the verified label table for the synthetic cohort.
# Returns invisible NULL after checking keyed labels, equal session and mouse
# weights, and paired inference.
test_engagement_mouse_values <- function(result, labels) {
  counts <- result$session_counts
  selections <- result$session_selections
  stopifnot(nrow(counts) == 15L, nrow(selections) == 135L,
            all(counts$label == labels$label[match(counts$session, labels$session)]),
            all(selections$label == labels$label[match(selections$session, labels$session)]))
  first <- engagement_only_row(counts, counts$mouse == "CT901" & counts$n_manual_reward == 2L)
  stopifnot(first$label == "criterion-met", first$manual_reward_denominator == 3L)
  missing <- engagement_only_row(counts, counts$mouse == "CT901" & counts$n_post_reward == 1L &
                                  counts$n_post_omission == 0L)
  stopifnot(is.na(missing$post_omission_minus_reward_s))
  reward <- engagement_only_row(selections, selections$session == missing$session & selections$selection == "after_reward")
  stopifnot(reward$median_s == 4)

  mice <- result$mouse_differences
  stopifnot(nrow(mice) == 49L, !anyDuplicated(mice[c("mouse", "endpoint")]))
  first_overall <- engagement_only_row(mice, mice$mouse == "CT901" & mice$endpoint == "overall_median")
  stopifnot(first_overall$mean_met_s == 10, first_overall$mean_unmet_s == 8, first_overall$n_met == 3L,
            first_overall$n_unmet == 1L, first_overall$difference_s == 2)
  first_iqr <- engagement_only_row(mice, mice$mouse == "CT901" & mice$endpoint == "overall_iqr")
  stopifnot(first_iqr$n_met == 2L, first_iqr$mean_met_s == 3.25, first_iqr$difference_s == 0.75)
  first_contrast <- engagement_only_row(mice, mice$mouse == "CT901" & mice$endpoint == "post_omission_minus_reward")
  stopifnot(first_contrast$n_met == 1L, first_contrast$n_unmet == 1L,
            first_contrast$mean_met_s == 2, first_contrast$mean_unmet_s == 1, first_contrast$difference_s == 1)
  missing_group <- engagement_only_row(mice, mice$mouse == "CT907" & mice$endpoint == "overall_median")
  stopifnot(missing_group$mean_met_s == 40, missing_group$n_met == 1L, missing_group$n_unmet == 0L,
            is.na(missing_group$mean_unmet_s), is.na(missing_group$difference_s))

  primary <- engagement_only_row(result$inference, result$inference$endpoint == "overall_median")
  differences <- c(2, 2, -2, 4, 0, 1e-12)
  average <- sum(differences) / 6
  spread <- sqrt(sum((differences - average)^2) / 5)
  half_width <- stats::qt(0.975, df = 5) * spread / sqrt(6)
  expected_p_t <- 2 * stats::pt(-abs(average * sqrt(6) / spread), df = 5)
  # Nonzero absolute values yield ranks 1, 3, 3, 3, 5. The positive sum is
  # 12; each exact tail contains five of the 32 equally likely sign patterns.
  stopifnot(primary$n_paired == 6L, primary$n_ranked == 5L, primary$wilcoxon_v == 12,
            primary$p_wilcoxon_raw == 10 / 32,
            isTRUE(all.equal(primary$mean_difference_s, average)),
            isTRUE(all.equal(primary$ci_lower_s, average - half_width)),
            isTRUE(all.equal(primary$ci_upper_s, average + half_width)),
            isTRUE(all.equal(primary$d_z, average / spread)),
            isTRUE(all.equal(primary$p_t_raw, expected_p_t)))
  invisible(NULL)
}

# Args: the cohort and pilot inference data.frames. Returns invisible NULL
# after checking two independent correction families and unavailable estimates.
test_engagement_inference_families <- function(inference, pilot) {
  primary <- inference[inference$family == "primary", ]
  secondary <- inference[inference$family == "secondary", ]
  stopifnot(nrow(primary) == 1L, primary$endpoint == "overall_median", nrow(secondary) == 6L,
            setequal(secondary$endpoint, c("overall_iqr", "first_correct", "after_reward", "after_omission",
                                           "after_incorrect", "post_omission_minus_reward")))
  no_pairs <- engagement_only_row(secondary, secondary$endpoint == "first_correct")
  all_zero <- engagement_only_row(secondary, secondary$endpoint == "after_incorrect")
  stopifnot(no_pairs$n_paired == 0L, no_pairs$t_reason == "no_paired_mice",
            no_pairs$wilcoxon_reason == "no_nonzero_ranks",
            all_zero$n_paired == 6L, all_zero$n_ranked == 0L, all_zero$t_reason == "zero_sample_sd",
            all_zero$wilcoxon_reason == "no_nonzero_ranks")
  reward <- engagement_only_row(secondary, secondary$endpoint == "after_reward")
  stopifnot(reward$p_wilcoxon_raw == 2 / 64, reward$p_wilcoxon_holm == 6 * 2 / 64,
            reward$p_wilcoxon_bonferroni == 6 * 2 / 64)
  for (method in c("p_t", "p_wilcoxon")) {
    raw <- paste0(method, "_raw")
    holm <- paste0(method, "_holm")
    bonferroni <- paste0(method, "_bonferroni")
    stopifnot(primary[[raw]] == primary[[holm]], primary[[raw]] == primary[[bonferroni]],
              sum(is.finite(secondary[[raw]])) == 4L,
              isTRUE(all.equal(secondary[[holm]], stats::p.adjust(secondary[[raw]], "holm", n = 6L))),
              isTRUE(all.equal(secondary[[bonferroni]], pmin(1, 6 * secondary[[raw]]))),
              all(is.na(pilot[c(raw, holm, bonferroni)])))
  }
  stopifnot(nrow(pilot) == 7L, setequal(pilot$endpoint, inference$endpoint), all(pilot$n_paired == 0L),
            all(pilot$t_reason == "no_paired_mice"), all(pilot$wilcoxon_reason == "no_nonzero_ranks"))
  invisible(NULL)
}

# Args: E2 support table. Returns invisible NULL after verifying trial support
# distributions and the session/mouse counts used for paired figure panels.
test_engagement_support <- function(support) {
  descriptive <- support[support$scope == "descriptive", ]
  paired <- support[support$scope == "paired", ]
  measures <- c("all_choices", "first_choice", "first_correct", "after_first_correct",
                "after_reward", "after_omission", "after_incorrect", "side_switch", "side_repeat",
                "n_post_omission", "n_post_reward", "n_manual_reward", "manual_reward_denominator")
  stopifnot(nrow(descriptive) == 2L * length(measures), !anyDuplicated(descriptive[c("label", "measure")]),
            setequal(descriptive$measure, measures), all(is.na(descriptive$endpoint)),
            setequal(descriptive$label, c("criterion-met", "criterion-unmet")))
  met <- descriptive[descriptive$label == "criterion-met", ]
  all_choices <- engagement_only_row(met, met$measure == "all_choices")
  stopifnot(all_choices$n_mice == 7L, all_choices$n_sessions == 9L, all_choices$total_count == 54L,
            all_choices$median_count == 6, all_choices$min_count == 1L, all_choices$max_count == 10L,
            met$total_count[met$measure == "n_manual_reward"] == 2L,
            met$total_count[met$measure == "manual_reward_denominator"] == 56L)

  met <- paired[paired$label == "criterion-met", ]
  overall <- engagement_only_row(met, met$endpoint == "overall_median")
  iqr <- engagement_only_row(met, met$endpoint == "overall_iqr")
  stopifnot(overall$n_mice == 6L, overall$n_sessions == 8L, overall$total_count == 44L,
            overall$median_count == 5.5, overall$max_count == 9L,
            iqr$n_mice == 6L, iqr$n_sessions == 7L, iqr$total_count == 43L, iqr$min_count == 4L)
  unmet <- engagement_only_row(paired, paired$label == "criterion-unmet" & paired$endpoint == "overall_median")
  stopifnot(unmet$n_mice == 6L, unmet$n_sessions == 6L, unmet$total_count == 30L, unmet$median_count == 5)
  contrast <- met[met$endpoint == "post_omission_minus_reward", ]
  stopifnot(nrow(contrast) == 2L, setequal(contrast$measure, c("n_post_omission", "n_post_reward")),
            all(contrast$n_mice == 6L), all(contrast$n_sessions == 6L),
            contrast$total_count[contrast$measure == "n_post_omission"] == 7L,
            contrast$total_count[contrast$measure == "n_post_reward"] == 8L)
  none <- engagement_only_row(met, met$endpoint == "first_correct")
  stopifnot(none$n_mice == 0L, none$n_sessions == 0L, none$total_count == 0L,
            all(is.na(c(none$median_count, none$min_count, none$max_count))))
  invisible(NULL)
}

implementation <- "src/Rcode/context_switch_engagement_summaries.R"
if (!file.exists(implementation)) stop("Missing engagement cohort implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
fixture <- engagement_cohort_fixture()
result <- module$summarize_engagement_cohort(fixture$results, fixture$labels)
pilot_id <- fixture$results[[1L]]$session_counts$session
pilot <- module$summarize_engagement_cohort(fixture$results[1L], fixture$labels[fixture$labels$session == pilot_id, ])
stopifnot(setequal(names(result), c("session_selections", "session_counts", "mouse_differences", "inference", "support")),
          nrow(pilot$session_counts) == 1L, nrow(pilot$session_selections) == 9L)
test_engagement_mouse_values(result, fixture$labels)
test_engagement_inference_families(result$inference, pilot$inference)
test_engagement_support(result$support)
cat("All engagement cohort tests passed.\n")
