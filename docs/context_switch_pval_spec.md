# Context-switch behavior across session performance groups

## Question and scope

For the same mice in lower-performance (Group 1) and higher-performance (Group 2) sessions, does choice behavior differ at choice 1, 2, 3, or 4? Does it differ on average over those four positions? Estimate all five contrasts for each of two outcomes. Performance group is an observational label for each individual session. Group definitions and the statistical test below are proposals for review.

Work proceeds in three stages. First compare regression formulas for predicting TTS in observed sessions. Second, establish which session features reliably identify proficiency and freeze the performance-group assignment rule. Third, estimate the paired higher- versus lower-performance choice contrasts. The [CV implementation plan](context_switch_TTS_CV_plan.md) translates the handoff into testable steps. WAIC is intentionally deferred. [TTS mixed-model CV handoff](tts_mixed_model_cv_handoff.md).

## Outcomes and block boundaries

- **Switch persistence.** Preserve the existing definition. Start at the first animal side choice after an actual change of context. At position k, divide the number choosing the previous side by the number of eligible blocks still contributing at k. Include the first new-side choice as a zero and stop there. An old/new/old/old sequence contributes 1, 0, missing, missing. Exclude a block if there is no new-side choice, or a no-choice or manual-reward trial precedes that choice. The existing code allows a manual reward on the new-side choice itself. Each block ends at its own boundary. A rapidly switching context can still contribute an early position. Later positions describe blocks with longer persistence.
- **Post-first-correct accuracy.** Within each block find the first valid correct side choice, regardless of reward delivery. Show it at x = 0, y = 1. At x = 1 through 4, divide the number correct by the number of anchored blocks with that many subsequent valid choices. Skip no-choice and manually rewarded trials. End the sequence at the block boundary. A correct choice on the last trial contributes only the anchor. Retain the existing block population, including the opening block, as the draft default.
- Positions are choice indices. Keep partial windows and count contributing blocks at every position. Show the accuracy anchor only where anchors exist. Exclude it from all five contrasts.

## Verification session

Reference: CT024, June 9, 2026, session prefix CT024_2026-06-09_143852. The processed directory contains both trial and summary CSV pairs. The existing accuracy function selects a single raw block before finding its anchor. Its dedicated block-boundary pytest passed. Independent reconstruction from the augmented trials, grouping by raw block and restarting at each first valid correct choice, matched all 258 included accuracy rows in block ID, trial ID, choice index, and correctness across this 62-block session. The current implementation satisfies the boundary requirement.

Use these combined counts from the saved summaries as acceptance targets for the collector:

| Outcome (successes / contributing blocks) | Anchor | Choice 1 | Choice 2 | Choice 3 | Choice 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous-side choice | - | 55/60 | 35/55 | 5/35 | 1/5 |
| Correct choice | 61/61 | 38/42 | 30/34 | 21/26 | 14/18 |

## Evidence for the TTS regression

TTS measures the number of behavioral choices before the first correct choice in a block. Immediate correctness is zero. A small reward slope means that an extra reward in the preceding block adds little to switching latency. A low intercept means a short predicted latency at zero previous rewards. Low residual spread means that switching latency is reproducible given the predictors. The three properties answer different questions. A consistently slow mouse can have both a flat slope and small residual spread.

Use one row per mouse, globally unique session, and original block ID. Reuse `prepare_tts_blocks()` and its audit. Preserve previous-block reward counts computed before filtering. Exclude session-initial blocks, which lack an observed predecessor. Report missing TTS, reward support, side coverage, incomplete blocks and task contingencies by session. A block ending before the first correct choice supplies no observed latency. Report its frequency by mouse and session; once performance labels exist, check differences by group because a performance-dependent completion rate changes which latencies the model describes. Keep metric-specific eligibility flags when joining the TTS and choice tables. [Block preparation](../src/Rcode/tts_data.R) and [existing TTS specification](SAC_behavior_prep.md).

### Candidate models and existing evidence

Use a Gaussian mixed model on the original trial scale as the starting approximation. Let `nrew` be the count of rewarded behavioral choices in the preceding block and `side` the current block's correct side (right reference). The tentative M2 formula is:

```r
tts ~ nrew + side + (nrew * side | session)
```

M2 estimates a population reward slope and a population side offset. It allows each session to vary in intercept, reward slope, side offset and reward-by-side slope difference, with correlations among those deviations. Thus the population slope difference is constrained to zero while individual sessions can show substantial differences. Partial pooling helps stabilize estimates for sparse sessions, but an estimate pulled toward the population mean is weak evidence about that session's proficiency.

| Candidate | Difference from M2 | Question |
| --- | --- | --- |
| M1 | Adds a fixed reward-by-side interaction | Is there a systematic slope difference between sides? |
| M2 | Additive fixed effects and interacting session effects | Can side-dependent reward slopes vary around a common population slope? |
| M3 | Drops the random reward-by-side interaction | Do session-specific side offsets and a single session slope suffice? |
| M4 | Adds the full random term at mouse level above session | Does pooling session effects within mouse improve held-out block prediction? |
| M5 | Pooled ordinary regression with a fixed reward-by-side interaction | How well does one line per side predict without mouse or session effects? |
| M6 | Adds a mouse random intercept to M2 | Does sharing a baseline across a mouse's sessions help? |
| M7 | Extends M6 to correlated mouse intercept, reward slope and side offset | Does sharing those additional effects help? M4 further adds a mouse reward-by-side interaction. |

The recorded cohort run used identical eligible blocks and maximum likelihood for the original M1-M4 comparison: 13,552 blocks, 216 sessions, nine mice. M2 had the lowest BIC (74,502.27) and a nonsingular fit. M4 had the lowest AIC (74,369.62) and a singular mouse-level covariance. Compare differences *within* each criterion. M2 is the historical reference. Select a working formula after reviewing all seven CV results. Preserve the cohort, formulas, contrasts, parameter counts, variance components and diagnostics with every comparison. [Cohort execution record](SAC_behavior_execution_log.md) and [candidate fits](../src/Rcode/tts_modeling.R).

### Stage 1 protocol and interpretation

**Target.** Predict the TTS of a held-out block given the other observed blocks of the same session. Compare M1-M7 on identical rows and folds. The handoff specifies the exact formulas, planned contrasts, outputs and failure handling. Its TTS, nRew and session_id correspond to the prepared R columns `tts`, `nrew` and globally unique `session`. Use the same right-reference side coding throughout. [CV handoff](tts_mixed_model_cv_handoff.md) and [R preparation](../src/Rcode/tts_data.R).

1. Prepare and audit the cohort once before splitting. In stable block order, randomly distribute each session's blocks evenly across K folds using a recorded seed (default 0). Target K = 10. Reduce it only as required for common coverage, report limiting sessions, and flag infeasibility if K < 2. On the saved nine-mouse cohort, the smallest of 216 sessions has 13 eligible blocks, every session contains both sides, and each observed session-side has at least four distinct reward counts. Ten folds are feasible by count. Still check rank and reward/side support on each **training** fold. Preserve the prepared first-block marker and original previous-reward values when subsetting.
2. Fit six mixed models by ML and M5 by ordinary least squares once per training fold. Predict test rows with all known mouse/session effects estimated on that fold and no new grouping levels. Save the shared assignments, row identities, predictions, squared errors and diagnostics. Report convergence, covariance singularity by level, rank failures and missing predictions separately. Retain finite predictions from converged singular fits, including M4. Flag incomplete scores and exclude them from full-cohort ranking. Inspect diagnostics on the all-data refit too.
3. For each model, compute one MSE per session over all its held-out blocks. Primary RMSE in trials is the square root of the mean session MSE. Also give pooled-block and equal-mouse RMSE. Report reference minus candidate MSE in squared trials for M5 to M1, M2 to M1, M3 to M2, and each step of M2 to M6 to M7 to M4. Show paired improvements by session and mouse and the corresponding RMSE change in trials. Overlapping training folds supply no independent replicates for a significance test. Review the magnitude and distribution of predictive gains before choosing a working formula. Record which mice, reward ranges and long-latency blocks drive the differences, how consistently the fits converge, and why those results support the choice. No minimum gain is required in advance.
4. Interleaving estimates prediction across the observed span of a session. Each row uses rewards from the previous original block to predict TTS in the current block. Preserve this lag when splitting. Inspect out-of-fold residuals in block order. If neighboring errors cluster or the ranking appears sensitive to local behavior, an optional check is to score consecutive test blocks and omit their immediate neighbors from training for that fold. A one-block buffer separates the original blocks supplying the response and lagged predictor across the split. It does not establish independence over longer intervals. Report model gains on matched test rows and training support under each split. Forward prediction requires a chronological design. Whole-session holdout is optional and addresses a separate question.
5. Report the predictive comparison before deciding whether the winning formula supports proficiency classification. M5 yields common slopes and intercepts for all sessions; it cannot provide session-specific proficiency coefficients. A small RMSE gain from a richer model likewise cannot establish that its individual coefficients are recoverable. Examine coefficient support, stability and recovery in stage 2. Reserve evaluation data for stage 3 if the final claim requires independent validation; document any overlap with the historical model-development cohort.

## From a fitted session to a proficiency label

**Proposed primary extraction if M2 is retained.** Combine fixed and session-specific coefficients on the original scale. Write the right-side intercept and slope as a and b, and the left-minus-right intercept and slope differences as d and e. Use A = a + d/2 and B = b + e/2 as the session's equal-side intercept and reward slope. These are invariant to which side is the reference. Compute S as the session sample SD of observed minus conditional side-specific fitted TTS on eligible calibration blocks (denominator n - 1). Export d and e for characterization only. Record support per side and the observed reward range. Flag extrapolation to zero rewards. M2's single fitted residual sigma is shared across sessions and cannot distinguish their variability.

The existing per-session elastic-net pipeline instead exports a rewards-only intercept, slope and sample residual SD. Its spread includes unmodeled side differences, and its penalty shrinks slopes. It is a valuable calibration reference since the exemplar lines are side-free. In the prior cohort, median rewards-only estimates at lambda.min were 2.103 trials, 0.123 trials per reward and 3.026 trials. Compare these coordinates with M2's on the same rows and inspect label changes by side imbalance, support and shrinkage. Agree on one extraction before fixing thresholds. [Session fits](../src/Rcode/tts_modeling.R) and [cohort execution record](SAC_behavior_execution_log.md).

| Feature | Working interpretation | Boundary to settle before classification |
| --- | --- | --- |
| B, trials per prior rewarded trial | Proposed signed slope < 0.5 | Strict inequality excludes exactly 0.5, the expert RL exemplar. A strongly negative slope passes this rule. Decide whether weak dependence means an absolute bound or an upper bound. |
| A, trials at zero previous rewards | Well-trained exemplar near 2 | Set an inclusive upper limit or a plausible interval; a typical value alone supplies neither. Check whether zero rewards is supported. |
| S, trials | Expert exemplar residual SD near 2 | Set a positive upper bound for this specific residual estimator. Raw TTS SD also reflects reward exposure and side mix. |

A higher-performance label requires **all three** conditions. Assign lower performance when the evidence establishes that at least one condition fails. Insufficient evidence of a pass alone leaves the session indeterminate. The expert inference and expert RL exemplars both use intercept 2 and residual SD 2; their slopes are 0 and 0.5 respectively. These are reference parameters, not measured decision boundaries. Inspect the joint feature distribution on calibration data, aggregate by mouse, and compare against known session histories if available. Prespecify exact inequalities, fit eligibility, minimum per-side block and reward support, and a rule for borderline uncertainty. Assess stability by refitting contiguous block resamples and reporting the proportion meeting all three criteria jointly. Small sessions can have deceptively small in-sample SD. Compare held-out residual spread as a sensitivity check. Sessions with insufficient support or an unstable fit remain indeterminate. Freeze settings and report label counts and sensitivity to plausible cutoffs before computing choice p-values. [Exemplar definitions](../src/Rcode/tts_results.R).

### Session performance and independence

Assign each session from its own behavioral evidence. A lower-performance day between two higher-performance days remains lower-performance. Keep mouse ID, date, protocol, feature estimates, uncertainty, support and reasons for exclusion or an indeterminate label. Recording problems are a separate data-quality field.

**The same first-correct event enters TTS and persistence.** In a clean eligible block, TTS = 2 gives two previous-side choices followed by the first new-side choice. That block contributes to the denominators at positions 1 through 3 and drops out at position 4. Selecting sessions with short, consistent TTS and then testing their persistence on those very blocks can manufacture separation even under stationary behavior. Post-first-correct accuracy also depends on which blocks reach an anchor with choices remaining. Model CV and Holm correction do not remove this selection effect.

For comparisons of performance groups, freeze the model and thresholds before inspecting group differences. A proposed design estimates session performance from calibration blocks and evaluates choices on disjoint blocks of that session. Fit any shared parameters used to assign labels using calibration data only; CV predictions from the model-comparison run cannot serve as independent session labels. Check whether enough blocks remain at choice 4 and whether performance drifts between segments. If labels and curves use the same blocks, interpret their relationship as descriptive because persistence enters the label through TTS. Record mouse-level paired support for each contrast.

## Session collection and figures

Read the per-session summary and trial CSVs produced by src/behavior_analysis/switch_persistence.py and called by src/main.py. Filenames use the session prefix, switch_persistence or post_first_correct_accuracy, and the suffix _summary.csv or _trials.csv. Whole-session summaries supply reference counts. For a disjoint evaluation segment, select trial-detail rows by mouse, full session and verified evaluation block ID before applying the existing outcome summarizers. Keep the block assignment for both metrics even where TTS is missing; each metric applies its own eligibility rules. Verify that selecting every block reproduces the stored summary counts. Distinguish missing files from a verified session with no eligible blocks.

Store one row per mouse, session, performance group, outcome, side stratum, and position. Keep integer successes, contributing blocks, and the unitless proportion. A zero denominator gives a missing proportion. Retain combined, L-to-R, and R-to-L for persistence, and combined, correct-side left, and correct-side right for accuracy. Combined counts must equal the sums of the directional counts. Record exclusions by reason.

At each position, average available session proportions equally within mouse and performance group. Retain paired estimates only where that mouse contributes in both groups at that position. Average paired mice equally for each group curve. Report contributing mice, sessions, and blocks by performance group and position, including any changes in mouse membership. No minimum above one contributing block per session-position is proposed for the initial descriptive analysis.

Plot combined sides in two panels with consistent group colors and light fill for +/- one sample SD across mouse means. Omit shading where fewer than two mice contribute. Use positions 1-4 for persistence and 0-4 for accuracy, with a labeled first-correct anchor at 100%. Label the probability axes and identify the weighting and spread in the caption. Proposed export is a light-background PNG. Accompany the curves with individual mouse differences by position so readers can see the pairing and between-mouse variation.

## Within-mouse and collected comparisons

Lead each result with the estimated change in behavior. Report one row per outcome and contrast (choices 1-4 and their average), including the mean paired change in percentage points, its pointwise 95% confidence interval, paired Cohen's d_z, number of paired mice, and raw and Holm-adjusted p-values. Include estimates regardless of p-value. Positive values mean greater persistence or greater accuracy in Group 2, depending on the outcome. The first-correct anchor is visual only.

Define D as the vector of Group 2 minus Group 1 changes across the mice eligible for that contrast. Compute d_z = mean(D) / sample_SD(D), including zero changes. For the four-choice average, first average each complete mouse's four changes, then standardize that vector. A large d_z can arise from a modest change that is very consistent across mice, which is why the percentage-point estimate leads the interpretation. When fewer than two mice contribute or the sample SD is zero, label d_z undefined and retain the raw change wherever estimable. [Definition of paired Cohen's d_z](https://lakens.github.io/statistical_inferences/06-effectsize.html).

Proposed interval for the mean change: use the paired t interval on D with n - 1 degrees of freedom, conditional on the frozen session labels. It assumes independent mice and approximately normal mouse differences, an important limitation with a small cohort. Show individual differences alongside it; report insufficient variation or replication when an interval cannot be estimated reliably. The interval describes precision of the mean change, the SD bands describe spread across mice, and the sign-test p-value below addresses consistency of direction. For the TTS regression, report reward slopes in trials per prior reward and intercepts in trials, with uncertainty, so readers can interpret their behavioral magnitude directly.

For each outcome and position, calculate each mouse's Group 2 minus Group 1 difference in percentage points. Retain both group estimates, the difference, and session and block support. These are the within-mouse comparisons. For the four-position contrast, average the four within-mouse differences with equal position weights. Require all four paired positions for that mouse. Report the resulting mouse count separately. This contrast estimates an average over choice positions, including when different blocks contribute at successive positions.

Across mice, report the mean and median paired difference and individual effects for each of the five contrasts. Proposed small-sample inference is a two-sided exact sign test across independent mice: among mice with a nonzero difference, are positive and negative differences equally likely? Report ties and effective mouse count. The sign test evaluates consistency of direction. The plotted difference of means also reflects effect magnitude. With five nonzero differences, even unanimous signs yield a two-sided p of 0.0625 before adjustment. Flag contrasts without informative pairs as untestable.

Proposed multiplicity family: the four position tests plus the four-position average for each outcome. Report raw and Holm-adjusted p-values for all five, using the prespecified family size even if a contrast lacks support. Use two such families if each outcome supports a separate scientific claim. For a single claim based on finding any difference in either figure, adjust across all ten instead. Fix the family before examining results. The anchor has no p-value. Individual mouse differences are descriptive; individual-mouse p-values would require a separate session-level analysis accounting for chronological dependence and enough sessions in each performance group.

## Implementation and acceptance after approval

Use the [regression CV implementation plan](context_switch_TTS_CV_plan.md) for stage 1. Its deliverable is a predictive comparison. The remaining acceptance checks belong to later stages.

- **Proficiency.** Use synthetic sessions with known slopes, intercepts and residual spreads to check recovery, side-reference invariance, sparse support, threshold boundaries and an isolated low-performance day. Record the evidence and uncertainty behind each label.
- **Choice comparisons.** Keep a versioned calibration/evaluation block manifest and a within-mouse table of both group estimates. Test partial blocks, anchor-only blocks, directional counts, zero versus missing support, changing mouse membership, four-choice weighting, ties and Holm adjustment. Include a stationary-performance simulation to check whether the labeling and evaluation procedure creates apparent group separation. Verify recovery with synthetic data, then check the CT024 whole-session counts and the retained evaluation subset before running the cohort.

## Decisions for the proficiency and performance-group comparison analyses

The primary regression CV protocol is specified above. Review its predictive gains before choosing a working formula. Resolve questions 1-3 when designing the proficiency analysis and question 4 before testing the performance-group contrasts.

1. Should proficiency use equal-side M2 estimates and side-adjusted session residual SD, or the existing rewards-only coordinates used to characterize the exemplars? What behavior should a strongly negative reward slope or exactly 0.5 represent?
2. What upper limits or ranges for intercept and residual SD are biologically defensible, and which mice or sessions can calibrate them? Review reward support and precision before treating a five-block executable fit as classifiable.
3. Which within-session blocks should determine the performance label and which should evaluate choices? Check support and temporal drift before fixing that split.
4. Are individual mouse effects sufficient for the within-mouse result? Are the two outcomes separate claims for multiplicity purposes?

## Note on predictive accuracy and proficiency classification

CV scores the predicted TTS at the reward counts actually observed. Proficiency classification asks how precisely a particular session's data establish its reward slope, intercept at zero previous rewards, and residual SD. For example, consider two hypothetical equal-side fitted lines in trials, A = 2.0 + 0.4 x nrew and B = 1.2 + 0.6 x nrew. Both predict 3.6 trials at four rewards. At five rewards they predict 4.0 and 4.2 trials. If most blocks follow four or five rewards, their held-out errors could be similar even though the slopes fall on opposite sides of the tentative 0.5 boundary. Blocks over a wider range of previous rewards help distinguish the slopes. Observations near zero also give the intercept a direct behavioral interpretation.

Partial pooling can predict sparse sessions well by borrowing information from other sessions. A slope near 0.5 can therefore reflect either substantial evidence from that session or considerable shrinkage toward the population estimate. Likewise, cohort CV RMSE measures held-out prediction error, whereas the proposed proficiency SD measures variation around one session's fitted line. When reviewing proficiency, display the session's data, reward support by side, fitted lines and uncertainty together. Assess how often all three criteria hold jointly under plausible fits. A borderline or poorly supported session can remain indeterminate.

The label describes behavioral performance on that day. Date and training history remain available for interpretation; neither overrides the session's classification.
