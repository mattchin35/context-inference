# Context-switch behavior across session performance groups

## What was compared?

How does the same mouse respond to a context change on days when it meets the performance criterion compared with days when it falls short?

- **Switch persistence.** After the correct side changes, how likely is the mouse to choose the previous side again, given that it has yet to switch?
- **Post-first-correct accuracy.** Once the mouse has chosen the correct side in a block, how likely is it to choose correctly on each subsequent choice?

We compare the first four choice positions separately and ask a fifth question about their [equally weighted average](#the-four-choice-average). All differences run in the same direction, **criterion-met minus criterion-unmet**. A negative persistence difference means less staying on the previous side. A positive accuracy difference means more correct choices after the first correct choice.

The December 15, 2026 analysis included **216 sessions from nine mice**. The working rule classified 135 sessions as higher performance (criterion-met, Group 2) and 81 as lower performance (criterion-unmet, Group 1). Each mouse contributed to both groups. A label describes performance on one day. Later sessions can fall below criterion again.

Across the four positions, mice showed **14.06 percentage points less persistence** and **5.11 points higher accuracy** in criterion-met sessions. These are exploratory associations. The session label and persistence both use the moment of the first correct choice, which can produce group differences even if underlying behavior is stable. [Results by choice](#results-by-choice) and [limits on interpretation](#what-can-we-infer-from-these-differences) explain the evidence.

## How does a session meet the criterion?

**Trials to switch (TTS)** counts behavioral choices before the first correct choice in a block. Immediate correctness gives TTS = 0. Two incorrect choices followed by a correct choice give TTS = 2. A block that ends without a correct choice has no observed TTS.

For each session independently, we fit an additive elastic-net regression, `tts ~ nrew + side`. It estimates a line for each current correct side, with a common slope for the number of rewarded choices in the preceding block (`nrew`). The penalty limits how strongly the fit can respond to noisy data. We use the penalty with the lowest cross-validated mean squared error (`lambda.min`).

The working rule, `fitted_primary` version 1, requires **all three** conditions on the unrounded estimates.

| Question | Session feature | Passing value |
| --- | --- | --- |
| How strongly does reward history predict switching time? | B, the predicted change in TTS per additional rewarded choice in the preceding block | Strictly between -0.5 and +0.5 choices per reward |
| How quickly would the mouse switch after zero rewards? | A, the mean of the left and right fitted intercepts, giving each side half the weight | At most 4 choices |
| How consistent is switching after accounting for reward history and side? | Residual interquartile range (IQR), the 75th minus 25th percentile of observed minus fitted TTS within this session | At most 3 choices |

Both slope endpoints fail. Equality passes for the intercept and IQR. A mouse could switch consistently late and pass the slope and spread conditions, which is why we also check the intercept. Side bias can affect the fitted lines but has no separate cutoff. A missing fit or required estimate yields an unavailable label. Recording quality is a separate issue.

The intercept can require extrapolation. If all left-side blocks followed at least two rewards, the left line must extend beyond the observed range to predict TTS at zero. In 81 sessions at least one side lacked a zero-reward observation, including 13 with no such observation on either side. We retain these sessions and flag the limitation. [Evidence for the estimator and thresholds](#evidence-for-the-tts-regression)

## Outcomes and block boundaries

Positions count animal choices. The two analyses begin at different events. Both stop at the original block boundary and keep partial sequences. A short block can contribute to early positions without contributing to later ones.

| Definition | Switch persistence | Post-first-correct accuracy |
| --- | --- | --- |
| Eligible blocks | An actual change of correct side followed by a choice of the new side in that block | Any block with a valid correct choice, including the opening block |
| Starting event | Choice 1 is the first side choice after the change | Position 0 is the first valid correct choice, regardless of reward delivery. Choice 1 is the next valid choice. |
| Denominator at choice k | Eligible blocks that reached k without an earlier new-side choice | Anchored blocks with at least k subsequent valid choices |
| Numerator at choice k | Blocks in that denominator where the mouse chose the previous side | Blocks in that denominator where the mouse chose correctly |
| No-choice and manual-reward trials | Exclude the block if either precedes the first new-side choice. A manual reward on that choice itself is allowed. | Skip these trials when finding the anchor and counting later choices. |
| Stopping rule | Count the first new-side choice as zero persistence, then stop. | Continue after errors until the block ends, displaying at most four choices after the anchor. |

For example, with three valid choices **old, new, old**, the block contributes 1, 0 and then no further persistence data. The final old choice is an error at accuracy position 1. When the first valid correct choice comes at the very end of a block, that block contributes only the accuracy anchor. The anchor is 100% by definition wherever observed and stays outside all five accuracy contrasts.

### Verification session

On June 9, CT024 had 62 recorded blocks. The TTS fit used 60 eligible blocks and gave B = 0, A = 1.62 choices and residual IQR = 1 choice. This session met the criterion. Its [combined counts](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/choice_counts.csv) illustrate why each outcome needs its own denominator.

| CT024_2026-06-09_143852 | Anchor | Choice 1 | Choice 2 | Choice 3 | Choice 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous-side choices / blocks still contributing | - | 55/60 | 35/55 | 5/35 | 1/5 |
| Blocks still contributing / starting persistence blocks | - | 60/60 | 55/60 | 35/60 | 5/60 |
| Correct choices / blocks reaching this accuracy position | 61/61 | 38/42 | 30/34 | 21/26 | 14/18 |

At choice 4, **persistence was 20%**. In one of the five remaining blocks, CT024 chose the old side again. **Retention was 8.3%**. Only five of the original 60 blocks reached that choice. Later persistence points describe a progressively selected set of slow switches.

The retention panel below persistence shows the fraction of starting blocks remaining at each choice. If a session starts with eligible blocks and none remain, retention is zero and persistence is undefined. With no starting blocks, both are undefined. Missing data cannot establish a zero. Retention follows the same averaging and pairing steps as the choice curves, using its own contributing sessions and mice. It is descriptive throughout.

## Choice behavior by performance group

### Within-mouse and collected comparisons

The unit of inference is the **mouse**. Blocks provide counts, sessions provide proportions, and each mouse supplies one difference per comparison. For each outcome and position k, the calculation proceeds in this order.

1. **Within a session**, sum successes and contributing blocks across the two directions, then divide successes by blocks. One contributing block suffices. Keep side-specific counts for inspection.
2. **Within a mouse**, average the available session proportions separately for each group. Each session has equal weight, so a long session cannot dominate a shorter one.
3. **Pair the groups** only when that mouse has an estimate in both groups at this position. A paired mouse contributes `D_mk = 100 * (met mean - unmet mean)` in percentage points. The sessions themselves need no one-to-one match.
4. **Across mice**, average the paired mice's met means for one curve and their unmet means for the other. Their difference in percentage points equals the arithmetic mean of the mouse differences. The saved tables report the contributing mice, sessions and blocks for each point.

An [individual-mouse figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/choice_comparison_CT024.png) can show a supported group even if the other group is missing. The June 9 session alone can supply a point for CT024 but cannot yield a paired difference. Shading shows one sample standard deviation (SD) across sessions in an individual mouse and across paired mouse means in the [cohort figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/choice_comparison_cohort.png). One observation supports a point but no SD. The bands describe variability. The confidence intervals below quantify uncertainty in the mean paired difference.

### The four-choice average

**First average within each mouse, then test those mouse averages.** For a given outcome, include a mouse only if it has paired differences at all four positions. The same blocks or sessions need not contribute at every position.

`D_m = (D_m1 + D_m2 + D_m3 + D_m4) / 4`

For example, CT024 had 10 criterion-met and 11 criterion-unmet sessions. At accuracy choice 1, its averages across met and unmet sessions were 84.21% and 69.85%, a difference of +14.36 percentage points. The [four differences for this mouse](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/mouse_differences.csv) give the following result.

| CT024 accuracy | Choice 1 | Choice 2 | Choice 3 | Choice 4 | Four-choice mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Met minus unmet (percentage points) | +14.36 | +6.78 | +5.60 | +5.08 | **+7.96** |

CT024 contributes **one value**, +7.96 points, to the accuracy average comparison. The mean of the nine mouse averages was +5.11 points. The tests, interval and standardized effect all use those nine values at full precision. The four individual p-values play no part in calculating the raw p-value for the average.

Each position gets one quarter of the weight. Pooling block counts across positions would give earlier choices more influence because more blocks reach them. Equal weighting keeps choice 4 equally important even when its estimate is noisier. If mouse membership varies by position, averaging the four visible gaps between cohort curves can give a different answer because only complete mice enter the average.

## How to read the inference table

For one row, let D be the vector of mouse differences for that choice or the four-choice average. There are ten rows, five per outcome. The accuracy anchor, retention, side-specific curves and individual mice have no separate tests.

**Magnitude and precision.** The mean of D gives the change in percentage points. The pointwise 95% t confidence interval describes uncertainty in that mean conditional on the session labels. It covers one comparison at a time, without adjustment for the other choices. Paired Cohen's `d_z = mean(D) / sample_SD(D)` expresses the change in units of the variation in differences across mice. Even a modest change can yield a large standardized effect if mice change consistently. Report the percentage-point difference first.

| Test | What does it ask? | Raw p | Holm p | Ordinary Bonferroni p |
| --- | --- | --- | --- | --- |
| Primary paired t | Is the mean mouse difference distinguishable from zero? | `p_t_raw` | **`p_t_holm`** | `p_t_bonferroni` |
| Secondary exact Wilcoxon signed-rank | Are the signs and ranks of the differences compatible with symmetry around zero? | `p_wilcoxon_raw` | `p_wilcoxon_holm` | `p_wilcoxon_bonferroni` |
| Historical exact sign | Among nonzero differences, are the two directions equally likely? | `p_raw` | `p_holm` | Unreported |

All tests are two-sided. The paired t-test is a one-sample t-test on D with n - 1 degrees of freedom. Its interpretation and the interval assume independent mice and approximately normal mouse differences. With nine mice, inspect the [individual differences](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/paired_mouse_differences.png) for unusually influential observations. Wilcoxon uses ranks of absolute differences, while the sign test ignores their sizes.

### Why can different choices have the same adjusted p-value?

Holm adjusts for multiple comparisons. We address two distinct scientific claims, one for persistence and one for accuracy. Each has a **family of five** comparisons, choices 1-4 and their average. We adjust each test method separately within each outcome. An untestable row stays missing and the planned family size remains five.

For the paired t-test of accuracy, sort the five raw p-values from smallest to largest. Multiply them in order by 5, 4, 3, 2 and 1. At each step keep the largest product seen so far, capped at 1. Return the adjusted values to their original rows.

| Accuracy contrast in sorted order | Raw p | Multiplier | Product | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Average | 0.004079 | 5 | 0.020397 | 0.020397 |
| Choice 1 | 0.013322 | 4 | 0.053290 | 0.053290 |
| Choice 4 | 0.014012 | 3 | 0.042037 | 0.053290 |
| Choice 3 | 0.018132 | 2 | 0.036265 | 0.053290 |
| Choice 2 | 0.049531 | 1 | 0.049531 | 0.053290 |

Choice 1 sets a value that none of the later products exceed. This explains the repeated 0.053290 despite different raw p-values. The secondary Bonferroni calculation multiplies **each raw p-value** by five and caps it at 1. Both corrections start from full-precision raw values. Only displayed values are rounded.

**Numerical details.** The t-test, interval and effect sizes retain all differences, including zeros. For sign and signed-rank calculations only, an absolute difference at or below `1e-12` percentage points counts as zero. Apply this tolerance to the final mouse contrast, after averaging when applicable. Count zeros as sign ties and omit them from ranking. Equal absolute differences receive their average rank. With no nonzero differences, both direction-based tests are unavailable. With fewer than two pairs or zero sample SD, the t-test, interval and `d_z` are unavailable. Keep estimable quantities and report method-specific failures, including when exact ranks cannot be tested. [Paired calculations](../src/Rcode/context_switch_paired_inference.R) and [choice aggregation](../src/Rcode/context_switch_choice_summaries.R)

## Results by choice

The [December 15 choice report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/SUMMARY.md) and its [inference table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/inference.csv) use nine paired mice in every row. Differences and pointwise intervals are in percentage points. Both p-value columns use Holm adjustment.

| Outcome | Choice | Mean difference | 95% CI | Paired d_z | Paired t p | Wilcoxon p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 1 | +1.90 | -1.81 to +5.61 | +0.39 | 0.271194 | 0.164063 |
| Persistence | 2 | -14.64 | -20.21 to -9.08 | -2.02 | 0.001429 | 0.019531 |
| Persistence | 3 | -23.83 | -32.82 to -14.84 | -2.04 | 0.001429 | 0.019531 |
| Persistence | 4 | -19.68 | -28.63 to -10.72 | -1.69 | 0.001936 | 0.019531 |
| **Persistence** | **Average** | **-14.06** | **-19.57 to -8.55** | **-1.96** | **0.001429** | **0.019531** |
| Accuracy | 1 | +6.87 | +1.86 to +11.88 | +1.05 | 0.053290 | 0.097656 |
| Accuracy | 2 | +3.57 | +0.01 to +7.12 | +0.77 | 0.053290 | 0.097656 |
| Accuracy | 3 | +3.68 | +0.81 to +6.55 | +0.99 | 0.053290 | 0.097656 |
| Accuracy | 4 | +6.31 | +1.66 to +10.96 | +1.04 | 0.053290 | 0.097656 |
| **Accuracy** | **Average** | **+5.11** | **+2.15 to +8.07** | **+1.33** | **0.020397** | **0.097656** |

**Persistence.** The first choice showed little evidence of a difference. At choices 2-4, all nine mice were less likely to stay on the previous side in criterion-met sessions. By choice 4, mean retention was 32.7% in met sessions and 53.8% in unmet sessions. The choice-4 persistence estimates therefore describe different subsets of the starting blocks.

**Accuracy.** Eight of nine mice had a positive four-choice average. At a 0.05 threshold, the primary test supports an average difference. All four individual Holm-adjusted p-values exceed 0.05 even though each pointwise interval excludes zero. The secondary signed-rank p-value for the average also exceeds 0.05. The evidence for higher accuracy is strongest for the mean change across positions.

### What can we infer from these differences?

The results describe associations with a working performance rule. Three features of the analysis limit stronger conclusions.

1. **Shared events.** In a clean switched block, TTS = 2 means two stays followed by a switch. That same block contributes 1, 1, 0 to persistence and disappears at choice 4. Selecting sessions with short, consistent TTS can therefore separate persistence curves even under stationary behavior. Accuracy also depends on which blocks reach a first correct choice with enough choices remaining. Model validation and multiplicity adjustment leave this selection in place.
2. **Calibration on this cohort.** The December 12 rule decision followed inspection of session fits and preceded the choice comparisons. The analysis treats those labels as fixed. It does not propagate uncertainty in the fitted features or the selection of cutoffs.
3. **Test selection after review.** The December 14 analysis tested consistency of direction. After reviewing the sign-test results, we chose the paired t-test on December 15 because the scientific question concerns the mean within-mouse change. The revised reports retained the same mouse differences and historical tests. This sequence makes the inference exploratory. [Verification and decision record](context_switch_paired_inference_plan.md#implementation-ledger)

### Does criterion attainment vary with prolonged task exposure?

Rank each mouse's sessions chronologically within the full cohort roster. For each group, find that mouse's median recorded position. Subtract the unmet median from the met median. For CT024, the met median was 16.5 and the unmet median was 7, giving a shift of +9.5 recorded positions. Each mouse supplies one such shift.

Across nine mice the **mean shift was +9.17 positions** (pointwise 95% CI +7.50 to +10.83, paired `d_z` = 4.23). The median shift was +9.5, with the middle half ranging from +7.5 to +9.5. The paired t-test evaluates the mean shift (p = 0.00000139). The exact Wilcoxon p-value was 0.003906. This separate comparison has family size one, so raw, Holm and Bonferroni p-values agree within method. Rank and sign tests use exact zero here. The historical sign result is `p_value`.

Every mouse had later median positions for met sessions. Every mouse also had at least one unmet session after first meeting criterion. Recorded order approximates prolonged exposure because gaps can hide training. It does not give an exact learning day or determine the label. [Session-order figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538/session_order_cohort.png) and [verified report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538/SUMMARY.md)

## Evidence for the TTS regression

Two analyses served different purposes. Mixed-model cross-validation (CV) asked which model predicts a held-out block in a known session. The independent session fits supplied the features for the performance rule. The choice comparisons use the latter.

### Which blocks supplied the regression data?

The historical `sac_tts_2026-11-08_195003_cohort` snapshot supplied **13,552 eligible blocks** across the same 216 sessions. Each row identifies a mouse, a unique session and an original block. The first block lacks a predecessor. Other exclusions include missing, nonfinite or negative TTS or previous reward count, and unknown correct side. The preceding block's rewards are determined before filtering. If block 6 drops out, block 7 still uses rewards from block 6.

The [block audit](../src/Rcode/tts_data.R) retains excluded rows. A missing first correct choice leaves latency unobserved, so a session with many unfinished blocks can appear faster among the blocks that remain. A last recorded block alone cannot establish truncation or the task contingencies. Those fields remain unknown without supporting evidence.

The [December 9 source audit](context_switch_TTS_CV_plan.md) found changed checksums for all 216 source files. Re-preparing them changed five session audits and added two eligible blocks, both in CT016. The 13,552 shared rows agreed on TTS, reward count and side. Keeping the historical snapshot preserved comparability with the original model fits. Choice outcomes came from whole-session behavioral summaries for that roster, with their own eligibility rules.

### Why use M3 for prediction?

The [original comparison](SAC_behavior_execution_log.md) favored M2 by BIC and M4 by AIC. To see how much the extra terms improved prediction, we compared [seven candidate formulas](tts_mixed_model_cv_handoff.md) on the same ten interleaved folds within each session (seed 0). Each round held out roughly one tenth of every session's blocks and fitted the models on the rest. The six Gaussian mixed models used maximum likelihood and predicted with the mouse and session effects available in each formula, estimated from training data. M5 was a pooled ordinary regression.

We calculated each session's mean squared error over its held-out blocks, averaged those errors equally across sessions, then took the square root. This root mean squared error (RMSE) is in choices. We also examined equal-mouse and pooled-block weighting. The folds share training data, so we evaluated the sizes and sources of gains without treating folds as independent replicates or setting a minimum gain in advance.

- **Session differences mattered.** Adding session effects reduced RMSE from 4.773 choices (M5) to 4.209 (M1). Mean squared error improved in 179 sessions and all nine mice.
- **Extra complexity yielded small overall gains.** All seven candidates predicted every eligible block. The six mixed models spanned only 0.00414 choices in primary RMSE. M4 scored best at 4.2057, but M4 and M7 had singular mouse-level covariance estimates in every fold. This limits interpretation of the separate mouse effects even when predictions are usable.
- **M3 was the simpler working choice.** M3 scored 4.2071 versus 4.2099 for M2 and had the lowest equal-mouse RMSE. Weighting blocks equally slightly favored M2 over M3. Individual sessions could differ more. In CT023 on May 22, two unusually long switches accounted for 83% of M3's net squared-error advantage. In CT016 on May 13, M2 better reflected different slopes on the two sides. [CV findings and diagnostics](context_switch_TTS_CV_plan.md#append-only-handoff-evidence)

M3 is `tts ~ nrew + side + (nrew + side | session)`. The intercept, reward slope and side offset can vary together across sessions. Within a session both sides share a slope. M2 also allows the slope difference between sides to vary across sessions. The evidence supports retaining that interaction for session characterization without requiring it for the primary label.

### Why prediction and classification can disagree

Consider two hypothetical fitted lines, `2.0 + 0.4 * nrew` and `1.2 + 0.6 * nrew`. Both predict 3.6 choices at four previous rewards. At five rewards their predictions are 4.0 and 4.2. If most observations lie there, the lines can predict similarly even though only the first slope passes. A wider reward range helps distinguish slopes, and observations near zero give direct evidence about the intercept.

Mixed models borrow information across sessions. That can improve prediction for a sparse session while making its slope reflect other sessions' data. The independent elastic net also shrinks coefficients, this time through its penalty. Neither a low prediction error nor a fitted slope near zero establishes how precisely a session meets the cutoffs.

### Single-session additive and interaction fits

Both [session fits](../src/Rcode/tts_criterion.R) used the same eligible blocks and saved tuning folds, standardized predictors, right as the reference side and elastic-net mixing parameter `alpha = 0.5`. Each formula selected its own penalty. The comparison describes what changes when switching between separately tuned formulas. Adding the interaction can also change the selected penalty and the other coefficients.

- For the additive fit, write predicted TTS as `a + b * nrew + c * left`, where `left` is 1 for a left-correct block and 0 otherwise. Then `B = b` and `A = a + c/2`. Residuals are observed minus fitted TTS on those same blocks. Their IQR describes within-session spread around the fit.
- The interaction fit adds `e * nrew * left`. Its slopes are b on the right and b + e on the left. The equal-side slope is `b + e/2` (`average_reward_slope`). The saved `reward_slope` alone gives the right slope. In 29 of the 189 interaction fits passing the mean-slope condition at `lambda.min`, at least one side reached or exceeded 0.5 in absolute value. Side-specific estimates and reward ranges help interpret that average.

At `lambda.min`, switching formulas changed slope status in six sessions. The median absolute changes in B, A and residual SD were 0.020 choices per reward, 0.053 choices and 0.018 choices. This comparison used SD for characterization. It did not measure agreement on the full IQR rule.

Changing the penalty mattered more. The `lambda.1se` rule takes the largest penalty with CV error within one estimated standard error of the minimum. With stronger shrinkage, additive slope passes rose from 187 to 212 and interaction passes from 189 to 212. All changes were toward passing. We chose the simpler additive fit at `lambda.min` to reduce this tendency. [Estimator comparison and session examples](context_switch_criterion_plan.md#implementation-ledger)

## Stage 3A - Session classification and training history

### Why use residual IQR?

The original expert examples used an intercept and residual SD near two choices. The session SD distribution showed no obvious boundary. SD gives unusually long switches considerable influence. Residual IQR captures the width of the middle half of deviations after accounting for side and reward history. A complementary measure asks how often the observed delay exceeds five choices, regardless of the fitted prediction.

In blinded review, two borderline sessions had residual IQRs of 3.02 and 3.18 choices despite SDs of 4.92 and 3.22. Two sessions judged acceptable, CT024 June 11 and CT017 May 17, had IQRs of 2.00 and 2.13. CT017 had six slow switches in 30 blocks and would fail both percentage limits. These judgments motivated the working thresholds. They provide calibration examples from this cohort, with no claim of a natural biological boundary.

### The seven implemented rules

All seven use the same eligible blocks and fitted additive slope. Only **`fitted_primary`** supplied the choice and recorded-order comparisons. A session must pass every condition in its row. The slope column gives a limit on the absolute value of B in choices per reward. Location and IQR are in choices.

| Rule | Absolute slope | Location | Spread or slow switches | Met | Unmet |
| --- | ---: | --- | --- | ---: | ---: |
| `fitted_primary` | < 0.5 | A <= 4 | Residual IQR <= 3 | 135 | 81 |
| `fitted_iqr_325` | < 0.5 | A <= 4 | Residual IQR <= 3.25 | 144 | 72 |
| `slow_15` | < 0.5 | A <= 4 | TTS > 5 in at most 15% of blocks | 107 | 109 |
| `slow_18` | < 0.5 | A <= 4 | TTS > 5 in at most 18% of blocks | 127 | 89 |
| `fitted_modified` | <= 0.4 | A <= 4 | Residual IQR <= 3.25 | 133 | 83 |
| `observed_iqr_3` | < 0.5 | Median TTS <= 4 | Observed IQR <= 3 | 121 | 95 |
| `observed_iqr_325` | < 0.5 | Median TTS <= 4 | Observed IQR <= 3.25 | 126 | 90 |

A slow switch takes **six or more** behavioral choices before the first correct choice. The percentage uses exact counts over eligible blocks. A zero denominator is unavailable. The observed rules use the median and IQR of the observed block values, combining both sides. These include variation associated with reward history and side. The fitted rule evaluates the baseline at zero previous rewards and measures spread after fitting. [Classification definitions](../src/Rcode/tts_session_classification.R)

**How much do labels move?** The modified rule gained eight sessions and lost ten. Comparing the primary and strict observed rules, 115 sessions met both, 75 met neither, 20 met only the fitted rule and six met only the observed rule. Thus 26 sessions changed classification despite a net difference of 14.

**What does indeterminate mean?** The inspection flag covers only the first four rows. Of 216 sessions, 102 met all four rules, 67 met none and 47 had mixed labels. Mixed sessions keep their primary binary label. This flag records disagreement across definitions. It does not measure estimation uncertainty or indicate missing data. All seven labels were available for every session.

The [characterization report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_session_classification/tts_session_classification_2026-12-14_201957/figures/tts_session_classification_2026-12-14_201958/SUMMARY.md) covers continuous features, failed conditions, reward and side support, rule transitions and recorded exposure. Separation on the defining features is expected by construction. Their paired differences are descriptive. The tables also retain residual SD and unscaled median absolute deviation (MAD) for observed TTS and residuals. For either series x, raw MAD is `median(abs(x - median(x)))`.

## How the underlying counts were verified

The [trial definitions](../src/behavior_analysis/switch_persistence.py) and [collector](../src/Rcode/context_switch_choice_counts.R) retain combined counts alongside both switch directions for persistence and both correct sides for accuracy. Before trimming the window, the collector checks that directional counts sum to the combined counts, that persistence blocks reaching the next position equal current stays, and that accuracy support never increases from the anchor.

Gaps, suspect counts and omitted accuracy positions through choice 4 trigger [trial-detail verification](../src/behavior_analysis/verify_context_switch_choice_counts.py). A short accuracy summary alone cannot establish zero remaining blocks. Consistent detail can confirm zero or recover a missing count. If verification fails, disputed cells remain unavailable with a reason. A missing summary is also unavailable. Reuse depends on the roster, selected sessions, collector identity and source fingerprints, including detail used for verification.

Independent reconstruction matched all 258 included accuracy rows for the 62-block CT024 pilot. Across the cohort, trial detail reproduced all 5,832 count cells, including 13 with zero contributing blocks. The December 15 reports preserved all 90 mouse differences and nine recorded-order shifts. See the [collection and classification record](context_switch_stage3a_plan.md) and [paired inference checks](context_switch_paired_inference_plan.md#implementation-ledger).

## Open questions

### Order of remaining work

Keep the `fitted_primary` version 1 rule fixed through steps 1-4. Preserve the whole-session results above as the reference. The held-out design below distinguishes agreed choices from proposals and open decisions.

1. **Check for circularity.** Run contiguous five-fold and ten-fold CV once each, plus a separate first-half versus second-half split. The optional simulation is deferred.
2. **Check robustness.** Inspect the group differences with each mouse left out in turn. Review sessions per group, contributing blocks at later choices, missing TTS and exclusion patterns by mouse and group. Decide separately whether resampling within sessions would help quantify label uncertainty.
3. **Investigate engagement.** Start with choice latency. Candidate summaries include the session median and IQR, changes over a session and timing around switches and first correct choices. Review no-choice and manual-reward rates alongside latency because a mouse that responds less often can still appear fast on completed choices. Define valid trials, timing, aggregation and any tests before comparing groups.
4. **Consolidate reporting.** Bring together session features, exposure, individual and cohort curves, retention, paired effects, uncertainty, test results and sensitivity checks. Ensure that each result identifies its rule, block selection and contributing mice, sessions and blocks.
5. **Compare performance criteria last.** The seven sets of labels already exist. Once the analyses above are ready, vary the rule while holding the data, block assignments, outcome definitions and weighting fixed. Compare changes in group membership, paired support, effect sizes, intervals, exposure and engagement. Show which conclusions persist across rules. Keep the primary reference even if another rule gives a smaller p-value.

### Circularity and held-out blocks

**Question.** If a session meets the criterion on one set of blocks, does the same mouse also behave differently on other blocks from that session? The whole-session comparison describes the sessions selected by the rule. The held-out comparison asks whether that distinction extends beyond the observations used to assign it.

#### Agreed split designs

Assign original recorded blocks from the frozen audit before applying the eligibility rules for TTS, persistence or accuracy. Call the blocks used to estimate performance the **classification set** and those reserved to measure behavior the **held-out set**. Use the same assignment for both outcomes. For reproducibility, number the N recorded blocks from 1 in their original order and end stretch j at `floor(j * N / K)`. For the chronological comparison, put the first `floor(N / 2)` blocks in the classification set. Preserve original block IDs for all joins.

| Design | Assignment | Scientific question |
| --- | --- | --- |
| Primary held-out analysis, five folds | Divide each session into five roughly equal stretches of consecutive blocks in chronological order. Hold out each stretch in turn, using about 80% of the session for classification and 20% for evaluation. | Does the distinction extend to a stretch of the session excluded from classification? |
| Sensitivity comparison, ten folds | Repeat the procedure with ten contiguous stretches, using about 90% for classification and 10% for evaluation. | How do the estimates change with more data for classification and fewer observations per evaluation fold? |
| Chronological comparison | Classify on the first half and evaluate on the second half. For CT024 on June 9, this gives 31 recorded blocks per half before exclusions. This fixed split gives one comparison. | Does earlier performance predict later behavior? Warm-up, fatigue or changes in motivation can affect this result. |

Report all three designs separately alongside the whole-session reference. Compare classification stability, paired mouse coverage and estimated differences. Give particular attention to support at choices 1-3. Keep the design simple even if choice 4 is less precise.

**Keep the rule fixed and re-estimate the label.** For each session and split, tune and fit the same additive elastic net using only eligible classification blocks. Require at least ten eligible blocks after boundary exclusions and form ten inner tuning folds within that set. Retain the [existing fit checks](../src/Rcode/tts_criterion.R) for variation in TTS, both sides and variation in reward count within at least one side. Recompute B, A and residual IQR and apply the unchanged `fitted_primary` cutoffs. Reusing a whole-session fit, penalty or label would let held-out behavior influence classification. Record failed or unsupported fits as unavailable with reasons. The ten-block minimum applies only to this held-out analysis.

**Preserve the reward history.** If held-out block 20 precedes classification block 21, the reward predictor for block 21 comes from block 20. Omit block 21 from the classification fit. Never replace its predictor with the rewards from an earlier retained block. Check every such boundary using original block IDs. The first-half classification design avoids this path automatically. Behavior in nearby blocks can still be correlated.

**Measure behavior on the assigned blocks.** Select the original trial-detail rows, retain the true context at each boundary and apply the existing outcome-specific inclusion rules. A block with missing TTS can still supply a choice outcome. Keep the accuracy anchor, retention and equal session and paired mouse weighting.

**Choice 4 in the held-out analysis.** Retain it where supported and show contributing blocks, sessions, folds and paired mice. Interpret sparse estimates cautiously. In the 216 whole sessions, median contributing blocks fell from 32.5 at choice 3 to 23 at choice 4 for persistence and from 38.5 to 33 for accuracy. These counts precede splitting. Missing choice 4 never removes a valid choice 1-3 estimate. If coverage makes choice 4 impractical for an outcome, omit that held-out contrast and its four-choice average together. Keep the whole-session reference unchanged.

#### Averaging the held-out comparisons

**Run the group comparison separately in each outer fold, then average each mouse's differences across folds within that design.** Each recorded block is assigned to evaluation once in the five-fold analysis and once in the ten-fold analysis. The inner folds used to tune the elastic net stay within the classification set.

1. **Within a fold**, assign each session one label from its classification blocks, or mark it unavailable. A session can change labels between folds. Use the held-out blocks to calculate session proportions, average sessions equally within each mouse and group, then subtract unmet from met in percentage points.
2. **Within a mouse and fold**, calculate each choice difference only where both groups contribute. A missing choice leaves that contrast unavailable. Calculate the four-choice average only when all four differences are available for that mouse in that fold.
3. **Across folds**, average each mouse's available differences separately for each outcome and contrast, giving each contributing fold equal weight. For example, if a mouse's choice-4 differences are -8 points, unavailable, -14, -10 and -12 points, its mean is -11 points from four of five folds, subject to the coverage rule below. Keep the contributing fold counts and block support visible. A sparse fold has as much weight as a well-supported one.

Each design contributes one difference per mouse per contrast to any cohort test. For the chronological comparison this is the single second-half difference. The two K-fold designs each give their own fold average. The designs reuse the same mice and blocks. Keep their estimates and p-values separate.

#### Shared-block diagnostic

Include the shared-block diagnostic for each of the three split designs. All rows compare criterion-met with criterion-unmet sessions within mouse. The last two use exactly the same label for each session in a given split.

| Comparison | Blocks used to assign labels | Blocks used to measure choices |
| --- | --- | --- |
| Existing whole-session reference | Full session | Full session |
| Shared-block diagnostic | Classification set | Classification set |
| Held-out comparison | Classification set | Held-out set |

In a five-fold split of 60 recorded blocks, one fold could assign 48 to classification and hold out 12. After the exclusions above, the fit assigns one label. The shared-block diagnostic measures choices on the classification portion. The held-out comparison measures choices on the other 12 blocks. Both use the same outcome definitions, so each contributes only the blocks eligible for that outcome.

Comparing the whole-session and held-out results changes both the evidence determining the labels and the observations being scored. The shared-block diagnostic keeps the labels fixed while changing which observations are scored. Show paired mouse and session coverage in both sets. A smaller held-out difference could reflect shared-event selection, differences in which blocks or sessions contribute, or changes in behavior over time. Subtracting the estimates cannot isolate the amount of circularity.

#### Coverage and inference

Apply the same coverage rules separately to shared and held-out results, for each outcome and contrast.

- **Session.** One contributing block suffices for a choice proportion. Zero blocks leave that position undefined.
- **Mouse within a fold.** Require at least one supported session in each group at that position. The four-choice average needs all four paired positions within that fold.
- **Mouse across folds.** Require at least half of the planned folds, rounded up (3 of 5 or 5 of 10). Count complete folds separately for the four-choice average. For the chronological comparison require support in the single split. Report missing contrasts with reasons.

Use the [existing mouse-level inference](#how-to-read-the-inference-table) for each comparison. Report the mean difference in percentage points, pointwise 95% t interval, paired Cohen's `d_z`, paired t and exact Wilcoxon signed-rank results with raw, Holm and ordinary Bonferroni p-values. Retain the two five-contrast families separately for each method and analysis, including untestable positions in the planned family size. Five-fold held-out results lead the interpretation. Ten-fold, chronological and shared-block results assess sensitivity. There is no adjustment across designs and no selection of a preferred result by p-value.

#### Coverage check before refitting, December 15, 2026

The [frozen roster and block audit](context_switch_TTS_CV_plan.md) matched their recorded checksums. The table counts session splits after excluding ineligible TTS rows and the classification row immediately following a held-out stretch where applicable. The last two columns count otherwise eligible splits with no held-out block at choice 4.

| Design | Classification sets passing input checks | Median eligible classification blocks | No persistence at choice 4 | No accuracy at choice 4 |
| --- | ---: | ---: | ---: | ---: |
| Five folds | 1,077 / 1,080 | 50 | 47 | 4 |
| Ten folds | 2,160 / 2,160 | 56 | 270 | 75 |
| First half vs second half | 211 / 216 | 31 | 1 | 0 |

Only the ten-block minimum excluded sets. The three five-fold losses all occurred in CT021 on May 21 (folds 2-4, nine blocks each). The distribution of usable blocks matters more than the count of empty session splits alone. Using whole-session labels solely to project group coverage, all nine mice had both groups represented at every position in every fold of each design, including choice 4. No models were refitted for this check.

Trial detail reproduced the saved combined denominators for choices 1-4. Three sessions had an extra final block outside the frozen audit (CT016 May 10, CT024 May 25 and June 3). None supplied an eligible choice for either outcome. Keep the frozen boundaries and log those differences. Reconcile any unmatched contributing block before scoring.

**Implementation acceptance.** Reproduce the counts above, then recheck coverage with the actual split-specific fits and labels before interpreting group differences. Report fit failures, changes from whole-session labels, contributing sessions per group, supported folds per mouse and final paired mice for each contrast. Check shared and held-out support separately. Explain any loss of paired mice and review the thresholds if support is poor. Keep the original cutoffs and never substitute whole-session labels for unavailable fits.

#### Optional add-on, deferred

A stationary-performance simulation could illustrate how shared events alone produce apparent separation. Draw two independent sets of block records per mock session from one fixed distribution per mouse. Keep each block's reward history, side, TTS and choice sequence together. Refit and classify on the first set, then compare group differences on that set and the second set over repeated draws. Shuffling finished labels would remove the link being studied. Independent draws lose the original task sequence and serial dependence, so the exercise cannot estimate the actual bias in this cohort. It is outside the planned held-out analysis.

### Other deferred questions

- **Estimator sensitivity.** Earlier comparisons with session-conditional M3 found only two or three label changes at each tested SD ceiling. Agreement under the current IQR rule is still open. A pooled fit could link mice's labels and compromise independence of their contrasts. MAD cutoffs and interaction sensitivity to swapping the reference side also remain deferred.
- **Mixed-model prediction.** Buffered CV may never be needed. In the interleaved design, the training block following a held-out block can use its rewards. Holding out contiguous stretches reduces such overlap. Omitting the adjacent original training block on each side also separates boundary information. This addresses a different question from the held-out behavioral comparison and is not a prerequisite for it. WAIC remains deferred.
