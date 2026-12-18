# Context-switch behavior across session performance groups

## What was compared?

How does the same mouse respond to a context change on days when it meets the performance criterion compared with days when it falls short?

- **Switch persistence.** After the correct side changes, how likely is the mouse to choose the previous side again, given that it has yet to switch?
- **Post-first-correct accuracy.** Once the mouse has chosen the correct side in a block, how likely is it to choose correctly on each subsequent choice?

We ask both questions at each of four choice positions and for their [equally weighted average](#the-four-choice-average). All performance-group differences are **criterion-met minus criterion-unmet**. A negative persistence difference means the mouse chose the previous side less often. A positive accuracy difference means it chose correctly more often after the first correct choice.

**Whole-session findings, December 15, 2026.** Across 216 sessions from nine mice, 135 sessions met the criterion (higher performance, Group 2) and 81 fell short (lower performance, Group 1). All nine mice contributed to both groups. The label describes performance that day. A mouse can fall below criterion again in a later session.

On average across choices 1-4, persistence was **14.06 percentage points lower** and accuracy was **5.11 points higher** in criterion-met sessions. These [associations are exploratory](#what-can-we-infer-from-these-differences). The first correct choice helps determine both the label and the persistence curve.

**Held-out findings, December 16, 2026.** On blocks excluded from the five-fold classification fits, persistence was **12.63 percentage points lower** and accuracy was **3.83 points higher**. The persistence difference also appeared in the ten-fold and chronological checks. The accuracy result varied with the test and split design. Both averages kept their direction when individual mice or the four early sessions were excluded. [Held-out results](#results-on-held-out-blocks) and [robustness results](#robustness-of-the-performance-group-comparisons)

| Where to look | What it covers |
| --- | --- |
| [Whole-session results](#results-by-choice) | Estimates by choice, recorded session order and limits on interpretation |
| [Held-out comparisons](#circularity-and-held-out-blocks) and [robustness](#robustness-of-the-performance-group-comparisons) | Results on separate blocks, paired support, omission checks and label stability |
| [Session-level choice latency](#session-level-choice-latency-and-engagement) | Across nine mice, the overall median showed no clear group difference. Choices after a correct reward omission were slower on criterion-met days. |
| [Technical reference](#technical-reference) | Statistical calculations, model selection, classification rules and data checks |
| [Routine reruns](#routine-reruns-for-cohorts-and-criterion-rules) | Selecting and checking a cohort, comparing rules, and reproducing a report |
| [Figures ready for review](#first-pass-figures-ready-for-review) and [pending comparisons](#pending-comparisons) | Six main figures, the worked example, supporting checks and the two planned comparisons |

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

**At choice 4, persistence was 20% and retention was 8.3%.** Of 60 starting blocks, five reached choice 4. In one of those five, CT024 chose the old side again. The two fractions answer different questions.

- Persistence (1/5) describes the behavior of the blocks still contributing. Later positions increasingly select for slow switches.
- Retention (5/60) describes how much of the original sample remains. The panel below persistence shows retention at each position.

A session with starting blocks but none remaining contributes zero retention and undefined persistence. With no starting blocks, both are undefined. Missing data cannot establish a zero. Retention is descriptive and follows the same averaging and pairing steps as the choice curves, using its own contributing sessions and mice.

## Choice behavior by performance group

### Within-mouse and collected comparisons

The unit of inference is the **mouse**. Blocks provide counts, sessions provide proportions, and each mouse supplies one difference per comparison. For each outcome and position k, the calculation proceeds in this order.

1. **Within a session**, sum successes and contributing blocks across the two directions, then divide successes by blocks. One contributing block suffices. Keep side-specific counts for inspection.
2. **Within a mouse**, average the available session proportions separately for each group. Each session has equal weight, so a long session cannot dominate a shorter one.
3. **Pair the groups** only when that mouse has an estimate in both groups at this position. A paired mouse contributes `D_mk = 100 * (met mean - unmet mean)` in percentage points. The sessions themselves need no one-to-one match.
4. **Across mice**, average the paired mice's met means for one curve and their unmet means for the other. Their difference in percentage points equals the arithmetic mean of the mouse differences. The saved tables report the contributing mice, sessions and blocks for each point.

An [individual-mouse figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/choice_comparison_CT024.png) can show a supported group even if the other group is missing. The June 9 session alone can supply a point for CT024 but cannot yield a paired difference. Shading shows one sample standard deviation (SD) across sessions in an individual mouse and across paired mouse means in the [cohort figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/choice_comparison_cohort.png). A single observation supports a point but no SD. The bands show variability within each group.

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

**Each row uses one difference per paired mouse.** The mean gives the change in percentage points. The pointwise 95% confidence interval (CI) describes uncertainty in that mean with the labels held fixed. Paired Cohen's `d_z` divides the mean by the sample SD of the mouse differences. A modest change can have a large standardized effect if it is consistent across mice.

The primary two-sided paired t-test asks whether the mean difference is distinguishable from zero. The secondary exact Wilcoxon signed-rank test uses the signs and ranks of the differences. We apply Holm adjustment separately to the five persistence comparisons and the five accuracy comparisons for each test. The intervals are unadjusted. The anchor, retention, side-specific curves and individual mice have no separate tests.

See the [test assumptions and column key](#statistical-methods-and-column-key) and the [worked Holm calculation](#why-can-different-choices-have-the-same-adjusted-p-value).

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

**Accuracy.** Eight of nine mice had a positive four-choice average. At a 0.05 threshold, the primary test supports an average difference. Each individual pointwise interval excludes zero, but all four adjusted p-values exceed 0.05. The signed-rank p-value for the average also exceeds 0.05. The evidence is strongest for the mean change across positions.

### Does criterion attainment vary with prolonged task exposure?

The exploratory analysis ranked each mouse's sessions chronologically within the full cohort roster. For each group, find that mouse's median recorded position. Subtract the unmet median from the met median. For CT024, the met median was 16.5 and the unmet median was 7, giving a shift of +9.5 recorded positions. Each mouse supplies one such shift. For a date- or session-filtered rerun, assign positions from the mouse's full recorded history on this task before applying the filter. [Rerun requirements](#routine-reruns-for-cohorts-and-criterion-rules)

Across nine mice the **mean shift was +9.17 positions** (pointwise 95% CI +7.50 to +10.83, paired `d_z` = 4.23). The median shift was +9.5, with the middle half ranging from +7.5 to +9.5. The paired t-test of the mean shift gave p = 0.00000139 and the exact Wilcoxon test gave p = 0.003906. Recorded order is a separate, single comparison.

Every mouse had later median positions for met sessions. Every mouse also had at least one unmet session after first meeting criterion. Recorded order approximates prolonged exposure because gaps can hide training. It does not give an exact learning day or determine the label. [Session-order figure](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538/session_order_cohort.png) and [verified report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538/SUMMARY.md)

### What can we infer from these differences?

The results describe associations with a working performance rule. Three features of the analysis limit stronger conclusions.

1. **Shared events.** In a clean switched block, TTS = 2 means two stays followed by a switch. That same block contributes 1, 1, 0 to persistence and disappears at choice 4. Selecting sessions with short, consistent TTS can therefore separate persistence curves even under stationary behavior. Accuracy also depends on which blocks reach a first correct choice with enough choices remaining. Model validation and multiplicity adjustment leave this selection in place.
2. **Calibration on this cohort.** The December 12 rule decision followed inspection of session fits and preceded the choice comparisons. The analysis treats those labels as fixed. It does not propagate uncertainty in the fitted features or the selection of cutoffs.
3. **Test selection after review.** The December 14 analysis tested consistency of direction. After reviewing the sign-test results, we chose the paired t-test on December 15 because the scientific question concerns the mean within-mouse change. The revised reports retained the same mouse differences and historical tests. This sequence makes the inference exploratory. [Verification and decision record](context_switch_paired_inference_plan.md#implementation-ledger)

## Circularity and held-out blocks

If a session meets the performance criterion on one set of blocks, does the same mouse also behave differently on other blocks from that session? We assigned the label using a **classification set** and measured choices on a separate **held-out set**. We kept the rule and thresholds fixed and estimated the label anew for each split.

We used five contiguous folds for the primary comparison. Within each fold, we compared choices on the classification blocks (shared) and on the blocks set aside (held out) using the same session labels. The ten-fold and first-half versus second-half designs checked sensitivity to the split. Each design attempted a fit for every split of the same 216 sessions. Failed fits have unavailable labels. See the [coverage check](#coverage-before-refitting). [Cohort report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/SUMMARY.md)

### Results on held-out blocks

All nine mice contributed to every contrast. The table gives the mean met-minus-unmet difference across four choices, in percentage points. [Behavioral curves](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/figures/heldout_figures_2026-12-16_082016/behavioral_curves.png) and [paired differences](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/figures/heldout_figures_2026-12-16_082016/effect_estimates.png)

| Analysis | Previous-side choice | Accuracy after the first correct choice |
| --- | ---: | ---: |
| Whole-session reference | -14.06 | +5.11 |
| Five-fold shared | -14.78 | +4.80 |
| **Five-fold held-out** | **-12.63** | **+3.83** |
| Ten-fold shared | -14.92 | +4.20 |
| Ten-fold held-out | -13.33 | +3.58 |
| Chronological, first half (shared) | -17.93 | +3.41 |
| Chronological, second half (held-out) | -11.37 | +2.53 |

**Previous-side choice.** The five-fold held-out average was -12.63 points (pointwise 95% CI -17.70 to -7.57, paired t Holm p = .00202, exact Wilcoxon Holm p = .0195). The difference appeared at choices 2-4. At the first choice it was +0.67 points (paired t Holm p = .633). The ten-fold and chronological held-out averages had primary adjusted p-values of .00253 and .00489. [Split inference table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/split_inference.csv)

**Accuracy.** The five-fold held-out average was +3.83 points (pointwise 95% CI +1.21 to +6.45, paired t Holm p = .0489, exact Wilcoxon Holm p = .0977). The ten-fold and chronological held-out averages remained positive, with primary adjusted p-values of .0700 and 1.00. The evidence for the accuracy increase varies with the test and the split design. [Split inference table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/split_inference.csv)

The persistence association extends to blocks excluded from fitting and tuning the split label. The persistence denominator still selects blocks that have reached each choice without switching. The label cutoffs were calibrated on this cohort, and adjacent blocks can be correlated. These results describe exploratory within-cohort associations.

### Shared-block diagnostic

The shared and held-out estimates use the same label for a session within each fold. In the five-fold analysis, the persistence difference was -14.78 points on the blocks used for classification and -12.63 points on the blocks set aside. The accuracy differences were +4.80 and +3.83 points. Each mouse contributed one difference to each cohort estimate after averaging its supported folds.

Moving from the whole session to the held-out result changes both the labels and the observations scored. The shared-versus-held-out comparison keeps the labels fixed within each fold. A smaller held-out difference could reflect shared events, differences in contributing sessions or blocks, or changes in behavior over time. The gap alone cannot quantify the bias from circularity. See the [worked fold](#one-fold-from-start-to-finish), [averaging steps](#averaging-the-held-out-comparisons) and [coverage requirements](#coverage-and-inference).

## Robustness of the performance-group comparisons

The four-choice persistence and accuracy differences kept their direction after excluding any one mouse or the four early sessions with incomplete switches. All 90 checks of paired mouse and fold membership agreed. Session labels were more sensitive to which blocks entered the fit. These descriptive checks used the saved `fitted_primary` labels, block assignments and [coverage rules](#coverage-and-inference). [Robustness report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/SUMMARY.md)

### Does any one mouse drive the effect?

With one mouse excluded at a time, the five-fold held-out persistence difference ranged from -13.85 to -11.28 points and the accuracy difference from +3.42 to +4.71 points. We removed each mouse's entire fold-averaged value and averaged the remaining mice. The same check applies to whole-session choices and recorded order and requires at least two paired mice. [Mouse influence summary](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/influence_summary.csv)

| Comparison | All nine mice | Lowest mean after omission | Highest mean after omission |
| --- | ---: | ---: | ---: |
| Whole-session four-choice persistence (percentage points) | -14.06 | -15.37 without CT016 | -12.55 without CT024 |
| Five-fold held-out four-choice persistence (percentage points) | -12.63 | -13.85 without CT016 | -11.28 without CT024 |
| Whole-session four-choice accuracy (percentage points) | +5.11 | +4.61 without CT021 | +6.01 without CT017 |
| Five-fold held-out four-choice accuracy (percentage points) | +3.83 | +3.42 without CT021 | +4.71 without CT017 |
| Recorded order (session positions) | +9.17 | +8.625 without CT017 | +9.50 without CT023 |

All five means kept their direction. Across the individual choices, the only change to or across zero was for the small first-choice difference in five-fold held-out persistence. These ranges describe the influence of individual mice. The [omission table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/influence_omissions.csv) records the full estimate, paired count and each reduced mean.

### Do the same observations support each comparison?

In the December 16 report, paired support agreed in all 90 membership checks, so the report used the original estimates throughout. Even at choice 4, every paired mouse-fold in the primary held-out design had at least three contributing sessions per criterion group for each outcome. [Membership checks](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/membership.csv) and [support table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/support.csv)

The report compared mouse IDs and, within each design, supported fold IDs. The same mice and folds can still contribute different sessions or blocks. See the [support and matching procedure](#support-and-matching-procedure).

### Could incomplete blocks change the picture?

In the frozen cohort, **84 of 154 nonopening blocks with invalid TTS were final blocks**. The other 70 came from the first two recorded sessions of two mice. Trial detail showed no valid correct choice before block end in any of the 70. A fit based on observed switches alone could make a session with many unfinished switches appear faster.

| Mouse | Session in 2026 | Nonfinal blocks with invalid TTS | Whole-session criterion |
| --- | --- | ---: | --- |
| CT016 | April 17 | 21 | Unmet |
| CT016 | April 20 | 15 | Met |
| CT017 | April 16 | 19 | Unmet |
| CT017 | April 17 | 15 | Unmet |

All four sessions remained in the main analysis. A separate descriptive check used saved counts and labels to recompute the whole-session and both five-fold comparisons after excluding all four. Every comparison retained nine paired mice and both five-fold portions retained all 45 mouse-folds per contrast. The held-out four-choice average moved from -12.63 to -12.74 percentage points for persistence and from +3.83 to +4.29 for accuracy. Excluding those sessions also removes early training experience, which could contribute to the change in estimates. [Estimates with the four sessions excluded](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/omissions.csv)

The [block audit](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/block_audit.csv) records counts and denominators by mouse and group. It counts each block once per outcome and reason, with separate counts by choice position where applicable.

| Outcome | What to distinguish |
| --- | --- |
| TTS | Separate the opening block from missing or invalid TTS in later blocks. Identify final blocks by the original session boundary. Position alone cannot explain why a block ended. |
| Persistence | Count actual context changes excluded for no switch, a preceding no-choice trial or a preceding manual reward. |
| Accuracy | Separate blocks with no valid correct choice from anchored blocks ending before a later choice. |

### How stable are the session labels?

In five folds, 65 of 216 sessions received both labels across valid fits, and 965 of 1,077 valid labels agreed with the whole-session label. In ten folds, 54 of 216 sessions received both labels, and 1,988 of 2,160 labels agreed. For the chronological comparison, 174 of 210 valid labels agreed. [Label stability table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/label_stability.csv) and [changed conditions](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/label_changes.csv)

The report gives met, unmet and unavailable fits by session, the fraction met among valid fits, which conditions changed when labels differed, and the number of sessions per mouse that received both labels. That fraction is undefined for a session with no valid fits. The chronological label is reported separately.

The fits share much of their input, so the fraction meeting criterion describes sensitivity to the split. The comparisons use the actual split labels. [Disagreement across the seven rules](#the-seven-implemented-rules) concerns a separate source of variation. Further resampling and restricting the comparison to stable sessions remain deferred.

<a id="planned-session-level-engagement-measures"></a>

## Session-level choice latency and engagement

Did the same mouse choose faster on days it met the performance criterion? Across all 216 sessions (135 met, 81 unmet), the primary comparison showed **no clear difference in overall median choice latency**. The estimate was 50 ms slower on met days, with a pointwise 95% interval from 63 ms faster to 162 ms slower. All nine mice contributed to every comparison using the whole-session `fitted_primary` version 1 labels. [Cohort report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/SUMMARY.md)

<a id="planned-engagement-tests-and-effect-sizes"></a>

### Within-mouse differences in choice latency

**After a correct choice went unrewarded, all nine mice took longer to make their next choice on criterion-met days**, by 190 ms on average. After a rewarded correct choice, the estimated difference was 7 ms. Within each session we subtracted the post-reward median from the post-omission median. This gap was 183 ms larger on met days and increased in eight mice. The two omission comparisons share the same post-omission choices. [Paired mouse differences](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/engagement_mouse_differences.png) and [post-omission session medians by mouse](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/engagement_session_latency_cloud_after_omission.png)

Within each mouse, we averaged the session summaries equally for each label and subtracted the unmet mean from the met mean. Each mouse contributed one difference with equal weight. The table gives the mean difference in milliseconds, its pointwise 95% t interval and paired Cohen's `d_z` (the mean mouse difference divided by the sample SD of those differences). Positive differences indicate longer latency, a wider IQR or a larger omission-minus-reward gap on met days. The two-sided paired t-test was primary and the exact Wilcoxon signed-rank test was secondary. The p-values use the planned families of one and six endpoints. The saved results also give raw and ordinary Bonferroni-adjusted p-values and effects in seconds. [Complete inference table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/inference.csv)

| Session endpoint | Met minus unmet (ms) | 95% CI (ms) | Paired `d_z` | Paired t, Holm p | Wilcoxon, Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Overall median (primary)** | +50 | -63 to +162 | 0.34 | 0.3386 | 0.2031 |
| Overall IQR | +144 | -292 to +581 | 0.25 | 0.9347 | 0.9922 |
| Median at first correct choice after context change | +131 | -57 to +319 | 0.53 | 0.4419 | 0.5156 |
| Median after rewarded correct choice | +7 | -26 to +40 | 0.16 | 0.9347 | 0.9922 |
| **Median after correct but unrewarded choice** | **+190** | **+79 to +302** | 1.31 | **0.0217** | **0.0234** |
| Median after incorrect choice | +181 | -48 to +410 | 0.61 | 0.4235 | 0.5156 |
| **Post-omission minus post-reward median** | **+183** | **+79 to +287** | 1.35 | **0.0217** | **0.0391** |

Both omission comparisons also met the 0.05 threshold under ordinary Bonferroni correction within the six secondary endpoints for both tests. The estimated slowing after an incorrect choice was similar in magnitude but less precise. These results describe a within-mouse association with performance. Engagement is one possible explanation. For every mouse, the median recorded session position was later in the met group, and the mix of preceding outcomes differed between groups. [Recorded session order](#does-criterion-attainment-vary-with-prolonged-task-exposure) and [choice latency group figure with paired statistics](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_criterion/summary_figures/context_switch_report_2026-12-17_160049/engagement_cohort_overview.png)

#### Which latency endpoints share a Holm correction?

Before the cohort latency tests, the plan designated **overall median latency** as the single endpoint for the main question about typical choice speed across all eligible choices. Its Holm p-value therefore equals its raw p-value (paired t, 0.3386). The **six secondary endpoints** form one family comprising overall IQR, median latency at the first correct choice after a context change, the three medians after reward, correct omission or error, and the within-session omission-minus-reward contrast. All six enter the correction even though the group figure displays only five of them. We applied Holm separately to the paired t and signed-rank p-values and reported secondary results regardless of the primary result. [Analysis plan](context_switch_engagement_plan.md#implementation-and-reuse) and [implemented adjustment](../src/Rcode/context_switch_engagement_summaries.R)

The choice of family depends on the claim. The planned split controls the chance of one or more false positives at or below 5% within each family for a given test method. If a positive result on **any of the seven** will support the same claim that choice latency differs by criterion status, a single Holm correction across all seven provides that 5% protection across the full set. Either grouping can accommodate shared mice and overlapping trials. [R documentation for Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)

As a sensitivity check, applying Holm to all seven saved raw paired t p-values gave 1.000 for the overall median, 0.0260 after a correct omission and 0.0253 for omission minus reward. Under the planned families those values were 0.3386, 0.0217 and 0.0217. Only the two omission-related comparisons fell below 0.05 under either grouping. The seven-endpoint signed-rank Holm p-values for these two comparisons were 0.0273 and 0.0469, respectively. The two results describe related contrasts on shared post-omission trials.

### Trial availability and session inclusion

The frozen blocks contained **135,787 recorded attempts and 134,996 eligible timed choices**. Opening blocks contributed to overall latency. Three known extra terminal blocks fell outside the frozen boundaries. Latency analyses excluded 778 uncoded attempts across 54 sessions and 13 explicit no-choice attempts. All 13 no-choice attempts were manually rewarded. The manual-reward fraction used all recorded in-scope attempts as its denominator. The audit found zero incomplete or contradictory choices. [Session counts and exclusions](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/session_counts.csv) and [processed outcome definitions](trial_outcomes.md)

Latency was the elapsed time from trial start to the unassisted left or right choice. Every selection required a verified block side, agreement between the action, raw state and recorded correctness, binary correctness and reward, and finite timestamps giving nonnegative elapsed time. A choice missing required information was ineligible throughout, including as a preceding choice. The same-block pairs used immediately consecutive attempts, so an uncoded or otherwise excluded attempt broke adjacency. [Trial selection code](../src/Rcode/context_switch_engagement.R)

In a block where the correct side changed, the first recorded unassisted choice on either side and the first such choice on the new correct side defined the two anchors before latency eligibility was checked. An earlier uncoded attempt left the later recorded anchor available. If an anchor failed eligibility, its latency stayed unavailable and a later choice could not replace it. An ineligible first correct choice also made its following-choice latency unavailable. Side switches and repeats compared the mouse's chosen side on consecutive eligible attempts in the same block.

For each of the nine selections, we saved the session median, IQR (75th minus 25th percentile) and timed trial count. One choice sufficed for a median and two for an IQR. Every session had at least ten choices in each selection and supplied both medians for the omission-minus-reward contrast. All 1,944 session-by-selection counts matched the independent baseline. [Session summaries](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/session_selections.csv) and [independent counts](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/engagement_baseline_2026-12-16/selection_counts.csv)

| Trial selection | Median count | Min-max | Sessions with fewer than 20 |
| --- | ---: | ---: | ---: |
| All valid choices | 664.5 | 154-987 | 0 |
| First choice after a context change | 64 | 14-114 | 5 |
| First correct choice after a context change | 63.5 | 13-113 | 6 |
| Choice immediately after that first correct choice | 52 | 11-97 | 11 |
| Choice after a rewarded correct choice | 178 | 34-306 | 0 |
| Choice after a correct but unrewarded choice | 42 | 10-91 | 18 |
| Choice after an incorrect choice | 333 | 68-645 | 0 |
| Side switch | 142 | 13-414 | 1 |
| Side repeat | 409 | 102-716 | 0 |

The median session contributed 48 timed choices following a correct but unrewarded choice on met days and 35 on unmet days. After an incorrect choice, the corresponding counts were 283 and 448. First-choice, after-first-correct, side-switch and side-repeat latencies were descriptive. The companion table gives trial counts by label, including both components of the omission-minus-reward contrast and the manual-reward fraction. [Companion table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/engagement_companion_table.png) and [numerical support](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_engagement/context_switch_engagement_2026-12-16_184058/support.csv)

## Technical reference

### Methods for the held-out comparison

#### Three uses of cross-validation

Cross-validation (CV) sets aside observations for a specific purpose. The purpose determines which observations can enter each fit.

| Analysis | What is set aside? | What do we learn? |
| --- | --- | --- |
| Mixed-model prediction, completed | Interleaved blocks from each known session | How accurately each candidate predicts TTS on other blocks. M3 was the working prediction model. |
| Elastic-net tuning, repeated inside each new fit | Eligible blocks within one session's classification set, in ten inner folds | Which penalty minimizes prediction error. The resulting session fit supplies the slope, intercept and residual IQR for the label. |
| Behavioral comparison, completed | A contiguous stretch of each session, called an outer fold | Whether the performance groups differ on choices that played no part in fitting or tuning their labels for that fold |

#### Which blocks are held out?

We ran each design once on the same roster. Both outcomes used the same splits. Each design has a separate result alongside the whole-session reference.

| Design | Classification and evaluation | Interpretation |
| --- | --- | --- |
| **Five folds, primary** | Classify on about 80% and evaluate on 20%. Hold out each of five stretches in turn. | How well does the distinction extend to other blocks in the session? |
| Ten folds, sensitivity check | Classify on about 90% and evaluate on 10%. Hold out each of ten stretches in turn. | Does a larger classification set and a smaller evaluation set change the estimates? |
| First half versus second half | Classify on the first half and evaluate once on the second half. For CT024 on June 9, each half contains 31 recorded blocks before exclusions. | Does early performance predict later behavior? Warm-up, fatigue or changes in motivation may contribute. |

Use the frozen audit to assign stretches **before** filtering blocks. Number the N recorded blocks from 1 in chronological order. Stretch j ends at `floor(j * N / K)` for K folds. For the chronological comparison, the first half ends at `floor(N / 2)`. Keep original block IDs when joining the fit and trial records.

#### One fold from start to finish

Consider a **hypothetical 60-block session** in the five-fold analysis. Each stretch has 12 blocks. Fold 2 holds out positions 13-24.

| Block positions | Assigned role | How they enter the analysis |
| --- | --- | --- |
| 1-12 | Classification | Position 1 lacks a previous block. Positions 2-12 can enter the TTS fit if eligible. |
| 13-24 | Held out | Use trial detail from these 12 blocks to score behavior. None enters the fit or penalty selection. |
| 25 | Classification | Exclude this row from the fit because its reward predictor comes from held-out block 24. |
| 26-60 | Classification | Use each eligible row with its original reward history. Position 26 still uses rewards from position 25. |

**Fit the label.** Of 48 positions assigned to classification, 47 remain after the reward-history exclusion. Removing the opening block leaves at most 46 regression rows. Missing TTS or other exclusions can reduce that count further. At every boundary, omit a classification row whose original predecessor is held out. Never substitute an earlier block's reward count. The chronological design avoids this path automatically. Neighboring behavior can still be correlated.

Each split requires at least ten eligible regression rows after exclusions, variation in TTS, both correct sides and variation in reward count within at least one side. The ten-row minimum supplements the [existing fit checks](../src/Rcode/tts_criterion.R) for this analysis only. The additive elastic net uses alpha 0.5, the right side as the reference and the `lambda.min` penalty. All standardization, tuning and fitted residuals use the classification rows. The ten shuffled inner folds use a seed of 12345 plus the zero-based session index in the full roster sorted by mouse and session. The [three unchanged cutoffs](#how-does-a-session-meet-the-criterion) apply to the split estimates. Failed fits carry an unavailable label and a reason. [Split fitter](../src/Rcode/context_switch_heldout_fits.R)

**Score the choices.** Use the [original outcome definitions](#outcomes-and-block-boundaries) on the trial records for each assigned portion. Preserve the actual context at the boundary. A block excluded from regression may still contribute to a choice outcome. For instance, if five of the 12 held-out blocks reach persistence choice 4 and two stay, the session proportion at that position is 2/5. The denominator counts only blocks that reached that choice.

Before filtering choices, match trial detail to the frozen audit by mouse, full session ID and original block ID. Use the accuracy detail's correct side in the current and preceding blocks to verify the previous side, current side and switch direction in the persistence detail. Where a frozen eligible TTS row exists, verify its side against the accuracy detail. A side mismatch stops scoring even if whole-session counts agree.

| Comparison | Evidence used for the label | Where choices are scored |
| --- | --- | --- |
| Existing whole-session reference | Eligible rows from the whole session | All 60 assigned blocks, subject to outcome eligibility |
| Shared-block diagnostic | Eligible rows among the 48 classification blocks | Positions 1-12 and 25-60 |
| Held-out comparison | The same fit as the shared-block diagnostic | Positions 13-24 |

#### Averaging the held-out comparisons

**Compute the group difference inside each fold. Average those differences within a mouse. Test one value per mouse.** Apply this sequence separately to the shared and held-out results for each design.

1. **Session to mouse.** In fold 2, repeat the split for every session. Each session has one label for this fold and can receive a different label in another fold. At each choice, average supported session proportions equally within each mouse and group. Calculate the [met-minus-unmet difference](#within-mouse-and-collected-comparisons) in percentage points.
2. **Four choices within a fold.** For each mouse and outcome, form the [four-choice average](#the-four-choice-average) only if all four paired differences exist in that fold. Missing choice 4 leaves choices 1-3 intact.
3. **Folds within a mouse.** Hold out each stretch once. Weight supported folds equally for each contrast. For example, choice-4 differences of -8, unavailable, -14, -10 and -12 points give **-11 points from four of five folds**. For the average contrast, use only folds with a complete four-choice average.
4. **Mice to cohort.** Average the eligible mice's final differences equally. The chronological comparison supplies one difference per mouse directly. Five folds from nine mice can supply 45 fold estimates, but the cohort test still has at most nine independent observations.

#### Coverage and inference

| Level | Minimum support for a contrast |
| --- | --- |
| Session at one choice | One contributing block. With zero contributing blocks, the choice probability is undefined. |
| Mouse in one fold | At least one supported session in each group for that choice. The four-choice average needs all four paired choices. |
| Mouse across folds | At least 3 of 5 or 5 of 10 folds for the contrast. For the chronological comparison, the single split must be supported. |

Apply the same coverage minima to all four choices. Retain supported choice-4 estimates and report their sparsity. Keep all five planned rows per outcome, with reasons for unavailable estimates. When a mouse lacks enough complete folds, its four-choice average is unavailable even if its individual choice estimates meet the coverage minima separately. A sparse fold receives the same weight as a well-supported one. Show contributing blocks, sessions, folds and mice. Keep the accuracy anchor and persistence retention descriptive.

Use the [same mouse-level effect estimates and tests](#how-to-read-the-inference-table) for each comparison, with raw, Holm and ordinary Bonferroni p-values for the paired t and exact Wilcoxon tests. Keep two families of five contrasts per method and analysis, including untestable positions. Report each design separately, without adjustment across designs or averaging p-values. The five-fold held-out result leads interpretation regardless of which design gives the smallest p-value.

### Statistical methods and column key

For each contrast, D contains one paired difference per mouse. Report the mean and its pointwise 95% t interval in the outcome's units (percentage points for choice probabilities, recorded-session positions for exposure and seconds for engagement). Paired Cohen's `d_z = mean(D) / sample_SD(D)`. The following columns belong to the [choice inference table](#results-by-choice). The historical sign test remains available for comparison with the December 14 analysis.

| Test | What does it ask? | Raw p | Holm p | Ordinary Bonferroni p |
| --- | --- | --- | --- | --- |
| Primary paired t | Is the mean mouse difference distinguishable from zero? | `p_t_raw` | **`p_t_holm`** | `p_t_bonferroni` |
| Secondary exact Wilcoxon signed-rank | Are the signs and ranks of the differences compatible with symmetry around zero? | `p_wilcoxon_raw` | `p_wilcoxon_holm` | `p_wilcoxon_bonferroni` |
| Historical exact sign | Among nonzero differences, are the two directions equally likely? | `p_raw` | `p_holm` | Unreported |

All tests are two-sided. The paired t-test is a one-sample t-test on D with n - 1 degrees of freedom. Its interpretation and the interval assume independent mice and approximately normal mouse differences. With nine mice, inspect the [individual differences](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/figures/paired_mouse_differences.png) for unusually influential observations. Wilcoxon uses ranks of absolute differences, while the sign test ignores their sizes.

**Recorded order** uses the same paired methods on shifts in session positions. Its single contrast forms a family of one, so raw, Holm and Bonferroni p-values agree within method. The sign and signed-rank tests use exact zero for order. The historical sign p-value is `p_value`.

#### Why can different choices have the same adjusted p-value?

Adjust each method separately for persistence and accuracy. Each outcome has a **family of five** comparisons, choices 1-4 and their average. An untestable row stays missing and still counts toward five.

For the paired t-test of accuracy, sort the five raw p-values from smallest to largest. Multiply them in order by 5, 4, 3, 2 and 1. At each step keep the largest product seen so far, capped at 1. Return the adjusted values to their original rows.

| Accuracy contrast in sorted order | Raw p | Multiplier | Product | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Average | 0.004079 | 5 | 0.020397 | 0.020397 |
| Choice 1 | 0.013322 | 4 | 0.053290 | 0.053290 |
| Choice 4 | 0.014012 | 3 | 0.042037 | 0.053290 |
| Choice 3 | 0.018132 | 2 | 0.036265 | 0.053290 |
| Choice 2 | 0.049531 | 1 | 0.049531 | 0.053290 |

Choice 1 sets a value that none of the later products exceed. This explains the repeated 0.053290 despite different raw p-values. The secondary Bonferroni calculation multiplies **each raw p-value** by five and caps it at 1. Both corrections start from full-precision raw values. Only displayed values are rounded.

#### Numerical rules for choice comparisons

The t-test, interval and effect sizes retain all differences, including zeros. For sign and signed-rank calculations only, an absolute difference at or below `1e-12` percentage points counts as zero. Apply this tolerance to the final mouse contrast, after averaging when applicable. Count zeros as sign ties and omit them from ranking. Equal absolute differences receive their average rank. With no nonzero differences, both direction-based tests are unavailable. With fewer than two pairs or zero sample SD, the t-test, interval and `d_z` are unavailable. Keep estimable quantities and report method-specific failures, including when exact ranks cannot be tested. [Paired calculations](../src/Rcode/context_switch_paired_inference.R) and [choice aggregation](../src/Rcode/context_switch_choice_summaries.R)

### Support and matching procedure

Reuse the [session support summary](../src/Rcode/plot_tts_session_classification.R), choice counts and fold coverage. For each mouse and group, show distinct contributing sessions, blocks per position and supported folds. Highlight estimates based on a single session or a single block and show retention alongside persistence. Keep support per fold separate from counts of distinct sessions, since a session can recur and change labels across folds.

**Check IDs first.** For each outcome and contrast, compare paired mouse IDs across designs. Within each design, compare shared and held-out mouse IDs and, for each mouse, supported fold IDs. Check the four-choice average using complete folds. Equal counts can conceal different IDs. Fold numbers have no common meaning across five and ten folds.

**Calculate matched estimates only if IDs differ.** When membership agrees, record that and stop. For affected contrasts, retain both original estimates and show the means restricted to common mice. If the shared and held-out folds differ, first average each mouse over the intersection of supported folds, still requiring 3 of 5 or 5 of 10. Report lost mice and mark an empty comparison unavailable. Even matched mice and folds can draw on different sessions or blocks.

### Evidence for the TTS regression

The mixed model predicts TTS for a new block in a known session. The independent session fits supply the features used to assign labels. See [three uses of cross-validation](#three-uses-of-cross-validation) for how those analyses relate to the behavioral comparison.

#### Which blocks supplied the regression data?

The historical `sac_tts_2026-11-08_195003_cohort` snapshot supplied **13,552 eligible blocks** across the same 216 sessions. Each row identifies a mouse, a unique session and an original block. The first block lacks a predecessor. Other exclusions include missing, nonfinite or negative TTS or previous reward count, and unknown correct side. The preceding block's rewards are determined before filtering. If block 6 drops out, block 7 still uses rewards from block 6.

The [block audit](../src/Rcode/tts_data.R) retains excluded rows. If the block ends before the first correct choice, TTS is unobserved, so a session with many unfinished blocks can appear faster among the blocks that remain. A last recorded block alone cannot establish truncation or the task contingencies. Those fields remain unknown without supporting evidence.

The [December 9 source audit](context_switch_TTS_CV_plan.md) found changed checksums for all 216 source files. Re-preparing them changed five session audits and added two eligible blocks, both in CT016. The 13,552 shared rows agreed on TTS, reward count and side. Keeping the historical snapshot preserved comparability with the original model fits. Choice outcomes came from whole-session behavioral summaries for that roster, with their own eligibility rules.

#### Why use M3 for prediction?

BIC favored M2 and AIC favored M4 in the [original comparison](SAC_behavior_execution_log.md). We tested [seven formulas](tts_mixed_model_cv_handoff.md) on the same ten interleaved folds within each session (seed 0). Each round held out about one tenth of every session. The six Gaussian mixed models used maximum likelihood and predicted with the mouse and session effects in each formula estimated on training blocks. M5 was pooled ordinary regression.

For each session, we calculated mean squared error across held-out blocks. Taking the square root of the equally weighted session mean gave the primary root mean squared error (RMSE) in choices. We also weighted mice or blocks equally. Folds shared training data, so we examined the gains descriptively without a preset cutoff.

- **Session differences mattered.** Adding session effects reduced RMSE from 4.773 choices (M5) to 4.209 (M1). Mean squared error improved in 179 sessions and all nine mice.
- **Extra complexity yielded small overall gains.** All seven candidates predicted every eligible block. The six mixed models spanned only 0.00414 choices in primary RMSE. M4 scored best at 4.2057, but M4 and M7 had singular mouse-level covariance estimates in every fold. This limits interpretation of the separate mouse effects even when predictions are usable.
- **M3 was the simpler working choice.** M3 scored 4.2071 versus 4.2099 for M2 and had the lowest equal-mouse RMSE. Weighting blocks equally slightly favored M2 over M3. Individual sessions could differ more. In CT023 on May 22, two unusually long switches accounted for 83% of M3's net squared-error advantage. In CT016 on May 13, M2 better reflected different slopes on the two sides. [CV findings and diagnostics](context_switch_TTS_CV_plan.md#append-only-handoff-evidence)

M3 is `tts ~ nrew + side + (nrew + side | session)`. The intercept, reward slope and side offset can vary together across sessions. Within a session both sides share a slope. M2 also allows the slope difference between sides to vary across sessions. The evidence supports retaining that interaction for session characterization without requiring it for the primary label.

#### How should CV handle a convergence warning?

For each mixed-model prediction fold, fit with the usual optimizer (`nloptwrap`). If it reports a convergence problem, retry once with `bobyqa` on the same training blocks, using the same formula, likelihood and convergence checks. Use the converged retry when available. If convergence remains unresolved, include usable predictions from the original fit in RMSE. Use the retry's warned fit when it is the only usable fit. This order is fixed before looking at held-out errors.

A usable fit has a full-rank fixed-effects design and produces finite predictions for the identified held-out blocks. Retain the existing checks on block identity and record singular fits separately. If a block genuinely lacks a usable prediction, report scored and expected counts and compare candidates on the same available blocks. Keep the usual equal-session weighting. The model table and Figure 1 caption must identify which folds converged on retry and which contributed predictions with an unresolved warning, even when coverage is complete. This policy applies to predictive RMSE. The elastic-net session labels use their existing fit criteria. [CV implementation plan](context_switch_TTS_CV_plan.md#optimizer-retry-and-reporting-follow-up)

#### Why prediction and classification can disagree

Consider two hypothetical fitted lines, `2.0 + 0.4 * nrew` and `1.2 + 0.6 * nrew`. Both predict 3.6 choices at four previous rewards. At five rewards their predictions are 4.0 and 4.2. If most observations lie there, the lines can predict similarly even though only the first slope passes. A wider reward range helps distinguish slopes, and observations near zero give direct evidence about the intercept.

Mixed models borrow information across sessions. That can improve prediction for a sparse session while making its slope reflect other sessions' data. The independent elastic net also shrinks coefficients, this time through its penalty. Neither a low prediction error nor a fitted slope near zero establishes how precisely a session meets the cutoffs.

#### Single-session additive and interaction fits

The [session fits](../src/Rcode/tts_criterion.R) shared eligible blocks, saved tuning folds, standardized predictors, a right-side reference and elastic-net mixing parameter `alpha = 0.5`. Each formula selected its own penalty. Adding the interaction can change both the penalty and the other coefficients.

- For the additive fit, write predicted TTS as `a + b * nrew + c * left`, where `left` is 1 for a left-correct block and 0 otherwise. Then `B = b` and `A = a + c/2`. Residuals are observed minus fitted TTS on those same blocks. Their IQR describes within-session spread around the fit.
- The interaction fit adds `e * nrew * left`. Its slopes are b on the right and b + e on the left. The equal-side slope is `b + e/2` (`average_reward_slope`). The saved `reward_slope` alone gives the right slope. In 29 of the 189 interaction fits passing the mean-slope condition at `lambda.min`, at least one side reached or exceeded 0.5 in absolute value. Side-specific estimates and reward ranges help interpret that average.

At `lambda.min`, switching formulas changed slope status in six sessions. The median absolute changes in B, A and residual SD were 0.020 choices per reward, 0.053 choices and 0.018 choices. This comparison used SD for characterization. It did not measure agreement on the full IQR rule.

Changing the penalty mattered more. The `lambda.1se` rule takes the largest penalty with CV error within one estimated standard error of the minimum. With stronger shrinkage, additive slope passes rose from 187 to 212 and interaction passes from 189 to 212. All changes were toward passing. We chose the simpler additive fit at `lambda.min` to reduce this tendency. [Estimator comparison and session examples](context_switch_criterion_plan.md#implementation-ledger)

### Stage 3A - Session classification and training history

#### Why use residual IQR?

The original expert examples used an intercept and residual SD near two choices. The session SD distribution showed no obvious boundary. SD gives unusually long switches considerable influence. Residual IQR captures the width of the middle half of deviations after accounting for side and reward history. A complementary measure asks how often the observed delay exceeds five choices, regardless of the fitted prediction.

In blinded review, two borderline sessions had residual IQRs of 3.02 and 3.18 choices despite SDs of 4.92 and 3.22. Two sessions judged acceptable, CT024 June 11 and CT017 May 17, had IQRs of 2.00 and 2.13. CT017 had six slow switches in 30 blocks and would fail both percentage limits. These judgments motivated the working thresholds. They provide calibration examples from this cohort, with no claim of a natural biological boundary.

#### The seven implemented rules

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

### How the underlying counts were verified

The [trial definitions](../src/behavior_analysis/switch_persistence.py) and [collector](../src/Rcode/context_switch_choice_counts.R) retain combined counts alongside both switch directions for persistence and both correct sides for accuracy. Before trimming the window, the collector checks that directional counts sum to the combined counts, that persistence blocks reaching the next position equal current stays, and that accuracy support never increases from the anchor.

Gaps, suspect counts and omitted accuracy positions through choice 4 trigger [trial-detail verification](../src/behavior_analysis/verify_context_switch_choice_counts.py). A short accuracy summary alone cannot establish zero remaining blocks. Consistent detail can confirm zero or recover a missing count. If verification fails, disputed cells remain unavailable with a reason. A missing summary is also unavailable. Reuse depends on the roster, selected sessions, collector identity and source fingerprints, including detail used for verification.

Independent reconstruction matched all 258 included accuracy rows for the 62-block CT024 pilot. Across the cohort, trial detail reproduced all 5,832 count cells, including 13 with zero contributing blocks. The December 15 reports preserved all 90 mouse differences and nine recorded-order shifts. See the [collection and classification record](context_switch_stage3a_plan.md) and [paired inference checks](context_switch_paired_inference_plan.md#implementation-ledger).

### Coverage before refitting

**December 15, 2026 feasibility check.** The [frozen roster and block audit](context_switch_TTS_CV_plan.md) matched their recorded checksums. We applied the split-specific input checks and used the existing whole-session labels to project group coverage before refitting.

In whole sessions, the median number of contributing blocks fell from 32.5 at choice 3 to 23 at choice 4 for persistence, and from 38.5 to 33 for accuracy. A shorter held-out stretch can contain no blocks that reach choice 4. The table counts **session splits**. The last two columns count splits that passed the classification input checks but had no held-out observations at choice 4 for that outcome.

| Design | Classification sets passing input checks | Median eligible classification blocks | No persistence at choice 4 | No accuracy at choice 4 |
| --- | ---: | ---: | ---: | ---: |
| Five folds | 1,077 / 1,080 | 50 | 47 | 4 |
| Ten folds | 2,160 / 2,160 | 56 | 270 | 75 |
| First half vs second half | 211 / 216 | 31 | 1 | 0 |

- **Insufficient input for a fit.** Only the ten-row minimum excluded splits after eligibility and reward-history checks. All three five-fold losses were CT021 on May 21, folds 2-4, with nine eligible rows each.
- **No contributing blocks.** In 270 ten-fold session splits, no held-out block reached persistence choice 4. Each such split leaves that session's choice-4 proportion undefined. Another session from the same mouse and group can still supply the estimate for that fold.
- **Paired support.** With whole-session labels, every mouse had both groups at every position for both outcomes. Shared and held-out membership matched in 45/45 five-fold and 90/90 ten-fold mouse-by-fold combinations and 9/9 chronological comparisons per position. Omitting the four early sessions left membership unchanged. This preview found no need for matched estimates.

Trial detail reproduced the saved combined denominators for choices 1-4. Three sessions had an extra final block outside the frozen audit (CT016 May 10, CT024 May 25 and June 3). None supplied an eligible choice for either outcome. Keep the frozen boundaries and log those differences. Reconcile any unmatched contributing block before scoring.

**December 16, 2026 verification.** The runner reproduced the pre-fit counts above and saved 3,456 split labels and 60 split inference rows. The final counts of successful fits were 1,077 for five folds, 2,160 for ten folds and 210 for the chronological split. The chronological count was one below the input preview. Holding out the sole nonzero TTS row in an inner fold left a constant training response for CT017 on April 16. The fit was recorded as unavailable. The [membership check](#do-the-same-observations-support-each-comparison) using actual split-specific labels confirmed the projected mouse and fold support. [Saved split labels](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/split_labels.csv)

## Routine reruns for cohorts and criterion rules

The current renderer reproduces the exploratory report from specific saved runs. The [rerun implementation plan](context_switch_rerun_plan.md) covers the requirements below. A single command should take a named cohort, one versioned reference rule and optional alternative rules, starting from processed session data and producing the reports.

### Select and check the cohort

- **Define the cohort.** Select mouse IDs and optionally dates or full session IDs. Save the resolved roster, the identities and checksums of the processed inputs, and the recorded task history used for exposure. For each mouse, number its identified recordings of this task in chronological order, starting at 1. Assign positions before filtering by date, session ID or data availability. A session can count toward exposure even when its latency is unavailable. A mouse's first session inside a date window can therefore be its twentieth recorded session on the task.
- **Preview before computing.** List selected sessions and check mouse/session identity, task inputs, required fields, units and original block alignment. Show which analyses each session can support, reasons for missing inputs and which downstream summaries can be generated. Distinguish coverage known at preview from fit success and paired support measured during the run.
- **Stop for a missing source trial file.** Before computing or reusing results, require the original `<session>_trials.csv` for every session being analyzed. If any are missing, stop the entire run. Display a prominent error listing each affected mouse, full session ID and expected file path. Preview reports the same blocking error. This check covers the selected cohort for a cohort run and the designated session for a pilot. Recordings used only to establish exposure order still count toward that history.
- **Retain partial support when the trial file is present.** Missing timing values can leave choice behavior usable. Regenerate missing derived trial detail when its inputs permit it. Apply outcome-specific eligibility and record the reason for each unavailable endpoint. A failed fit or missing rule feature gives an unavailable label. A mouse with data in only one group retains its group summary and contributes to paired inference only for endpoints with both groups. Flag ambiguous identities or block mappings before using the affected data. [Trial eligibility](#trial-availability-and-session-inclusion) and [paired coverage](#coverage-and-inference)
- **Replay or refresh explicitly.** Replay the saved roster and inputs by default. If an input has changed and the saved version is unavailable, stop the replay and identify the affected session. An explicit refresh creates a new snapshot and lists added, removed and changed sessions. Analyze future cohorts separately by default. For a replication, fix the rule, primary contrasts, analysis settings and what would count as replication before inspecting outcomes. Record recalibration as a new rule version.

### Compare rules within a cohort

For the exploratory cohort, `fitted_primary` version 1 is the reference. Each requested rule must define its features, units, cutoffs and whether equality passes. Keep eligibility, block boundaries, folds, seeds, outcome definitions and weights fixed across rules for a given cohort. Use whole-session labels for whole-session choice, exposure and latency. For held-out behavior, calculate **every** feature used to label a split, including observed TTS summaries, from its classification blocks alone. Score the shared and held-out portions with that split's labels. [Rule definitions](#the-seven-implemented-rules) and [held-out procedure](#one-fold-from-start-to-finish)

Produce one full report for the reference. When alternatives are requested, also produce one compact report comparing each alternative with that reference. Any alternative can be selected for a full report. The comparison must show:

1. Counts of met, unmet and unavailable sessions by mouse and rule, plus the IDs of sessions whose labels changed and the direction of each change.
2. Paired support, met-minus-unmet effects and pointwise intervals for block-entry persistence, post-first-correct accuracy, recorded task exposure and choice latency. Show whole-session and held-out choice estimates, leading with five-fold held-out. Retain the specified effect sizes, tests and correction families within each rule. Treat differences across rules as sensitivity analyses.
3. Show one estimate per rule using all mice supported under that rule. The same mice can give different estimates because a rule can move sessions between groups. Add a second estimate per rule on common support only when the contributing mouse IDs differ or, for a given split design and portion, the contributing fold IDs differ within a mouse. Apply the existing fold thresholds and report any losses or unavailable estimates. [Support and matching procedure](#support-and-matching-procedure)

### Regenerate the reports

The command should generate missing downstream summaries and pass each stage's outputs directly to the next. Reuse completed work when its inputs, settings and calculation version match. A threshold-only change can reuse the underlying whole-session and split features where available, choice counts and session latencies. Reapply the rule and rebuild affected comparisons, checks and figures. A rule using a new estimator also requires recalculating the features it supplies. A graphics-only revision should read the saved numerical results.

A refresh can discover an earlier recording outside the selected date range and change a selected session's exposure rank. Compare the saved rank for each mouse and session before reusing results that publish or depend on rank. Update affected tables, comparisons and figures using the existing fits when their inputs still match.

Verify that every table and copied figure belongs to the intended cohort, and that label-dependent results use the requested rule and version. For robustness, verify the full selected roster against the exposure and held-out run records. Keep sessions without a block audit on the roster with a reason. Verify every held-out result the run records as produced. Derive figure values, cutoffs, group counts, support and captions from that run. Run the leave-one-mouse-out check on the selected mice. The four named early-session omissions and historical block exceptions apply only to their documented exploratory data. Any analogous check for a future cohort needs its own rationale.

Save a dated report with the resolved roster, inputs, rule definitions, analysis versions, settings and source results. Each cohort opens at its current snapshot. Within each snapshot and rule selection, link to the latest completed report. Rerendering an archived snapshot updates its own report link. Acceptance includes reproducing the exploratory reference, recovering the 135/81 versus 144/72 met/unmet counts for the two fitted IQR cutoffs, and rendering a different roster without depending on the historical example or omission IDs.

#### Choose the worked example

The published exploratory report uses CT024 on June 9 (met) and June 1 (unmet), with block 3 from June 9. For a new cohort, use the reference rule's whole-session labels to select an example.

1. Across the selected cohort, choose the **earliest met session** with a block suitable for both choice outcomes and an earlier unmet session from the same mouse. Pair it with that mouse's **most recent earlier unmet session** in the cohort. Use recorded start times for both selections. Break ties by mouse ID, then full session ID in ascending order.
2. In the met session, take the first block in recorded order that contributed to the TTS fit and meets the [eligibility rules for both choice outcomes](#outcomes-and-block-boundaries). The choice ending persistence must also be the first correct choice anchoring accuracy, with at least one later valid choice in that block. A specified pair and block can override the chronological selection if they meet the same eligibility conditions.
3. Save the mouse, both full session IDs and the original block ID. Keep that pair and block fixed across alternative rules and show the labels each rule assigns, even when a label changes or is unavailable. If no eligible example exists, mark the illustration unavailable and continue the cohort report.

<a id="order-of-remaining-work"></a>

## Reporting status

<a id="first-pass-reporting"></a>

### First-pass figures ready for review

All six main figures and the supporting figures have been rendered. The table gives their reading order and the points to check during review. The worked example starts in Figure 1 and recurs as the report explains how a session earns its whole-session `fitted_primary` version 1 label and how its choices enter the behavioral curves. [Implementation handoff and figure inventory](context_switch_reporting_plan.md)

| Main figure | How to read it |
| --- | --- |
| 1. Why use M3 to predict TTS? | Start with TTS on one recorded block, then compare held-out RMSE in choices with sessions weighted equally. The pooled model scored 4.773. The six mixed models spanned only 0.004 choices. M3 scored 4.207 and uses a common reward slope across sides within a session. The small predictive gains from extra terms support that simpler working model. [Model comparison](#why-use-m3-for-prediction) |
| 2. Why fit each session with the additive elastic net at `lambda.min`? | The worked fit shows block TTS against previous-block reward count for both correct sides. The cohort plot follows each session's slope across penalties. Stronger shrinkage at `lambda.1se` moved 25 more sessions inside the strict slope cutoff of +/-0.5 choices per reward (187 to 212 of 216). This motivates the penalty choice before applying the full rule. [Session fits and penalties](#single-session-additive-and-interaction-fits) |
| 3. Which sessions met criterion? | Locate both worked sessions against the three cutoffs. The absolute reward slope must be below 0.5 choices per reward, the equal-side intercept at most 4 choices, and the residual IQR at most 3 choices. The counts by mouse sum to 135 met and 81 unmet sessions across nine mice. [Criterion definitions](#how-does-a-session-meet-the-criterion) |
| 4. When in training did sessions meet criterion? | Each mouse's timeline shows the labels in recorded order. The adjacent panel gives its met-minus-unmet shift in median session position. The mean shift was +9.17 recorded sessions. Gaps limit how closely recorded order measures training exposure. [Session-order results](#does-criterion-attainment-vary-with-prolonged-task-exposure) |
| 5. How did choices change at block entry and after the first correct choice? | Read previous-side persistence together with the fraction of starting blocks still contributing. Accuracy starts at the first correct choice and follows the next four choices. Individual mouse differences accompany the position-specific and four-choice effects in percentage points, pointwise 95% intervals, paired effect sizes and Holm-adjusted p-values. The supporting figures examine the choices shared between TTS and persistence. [Choice results](#results-by-choice) |
| 6. How did choice latency vary with criterion status? | Start with overall median latency from trial start to unassisted choice, then compare choices after a correct omission and after reward. Each of the six paired panels gives the mean difference in ms, pointwise 95% t interval, signed paired `d_z` and two-sided paired t p-value. The caption gives the same statistics for omission minus reward. The overall median has a family of one. The other p-values use Holm across six secondary endpoints, including the subtraction. The text checks one family of seven for each test method. Per-mouse figures are descriptive. Engagement is one possible interpretation. [Latency results](#session-level-choice-latency-and-engagement) and [choice of Holm families](#which-latency-endpoints-share-a-holm-correction) |

**Published worked example.** In CT024 on June 9, block 3 followed one rewarded choice in the preceding block. The correct side changed from right to left. On trials 9-14 the mouse chose **right, right, right, left, right, left**. The first three choices give TTS = 3. The first left choice (trial 12) ended persistence and anchored accuracy even though it went unrewarded. Trial 13 therefore contributes an error at accuracy choice 1 and a latency after a correct omission. The ring in the session fit marks this block. [Recorded trials](/home/matt/Documents/EXPERIMENTS/contextProjectData/CT024/CT024_20260609_latent_inference/processed/CT024_2026-06-09_143852_trials.csv), [session counts by choice](#verification-session) and [worked-example selection for reruns](#choose-the-worked-example)

Across the 60 eligible June 9 blocks, the reward slope was 0, the equal-side intercept was 1.62 choices and residual IQR was 1 choice. All three passed. The comparison session is June 1, CT024's closest preceding recorded unmet session. Across its 49 eligible blocks the slope was 0.187, the intercept was 3.41 and residual IQR was 3.53. Only the spread exceeded its cutoff. This pair illustrates how the spread cutoff affects the label. Cohort effects use all supported sessions within each mouse. [Session labels and fitted values](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539/labels.csv)

**Supporting figures.** Figure 5 links to the whole-session, shared-block and held-out estimates for both choice outcomes. Five contiguous folds provide the primary comparison. The ten-fold and chronological splits check its sensitivity. The robustness panels show how the estimates move when individual mice or the four early sessions are omitted and how many blocks and sessions contribute at later positions. [Held-out results](#results-on-held-out-blocks) and [robustness checks](#robustness-of-the-performance-group-comparisons)

**Review the rendered first pass.** The dated report is ready for figure-by-figure review. Favor individual observations where legible (block TTS, session latencies, or paired mouse differences). In dense panels, show their spread with a distribution or quantiles. State what each point represents, the contributing counts and units, and whether a band shows observed spread or uncertainty in the estimate. Behavioral inference uses paired mouse differences. [Rendered report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/tts_criterion/summary_figures/context_switch_report_2026-12-17_160049/REPORT.md)

<a id="second-pass-and-remaining-comparisons"></a>

### Pending comparisons

1. **Assess the contribution of reward count and side.** In the second modeling pass, compare M3 with session-intercept-only, reward-only and side-only models on the same frozen blocks and held-out folds, using the same RMSE weighting. For each omitted predictor remove both its fixed and session-varying effects. Use these comparisons to assess what each predictor adds to held-out prediction. All seven first-pass candidates include both predictors.
2. **Compare performance criteria last in the exploratory reporting sequence.** Use the [routine rerun requirements](#routine-reruns-for-cohorts-and-criterion-rules) for the seven-rule sensitivity report. Keep the exploratory primary reference regardless of p-values. A separate rerun that changes only the criterion can use the existing model fits independently of the reduced-model comparison.

### Future supplement on reward at the first correct choice

Does the criterion-met versus criterion-unmet difference in subsequent accuracy depend on whether the mouse received a reward for its first correct choice? The main report pools both outcomes. A future supplementary figure will show the whole-session accuracy comparison separately for blocks with a **rewarded first correct choice** and blocks with a **correct omission**.

Use the existing [accuracy anchor and block boundaries](#outcomes-and-block-boundaries), including eligible opening blocks. Identify the first valid, unassisted correct choice (position 0) and match it to its recorded reward by full session ID, trial ID and verified block mapping. A reward of 1 assigns the block to rewarded and 0 to omission. If the anchor reward cannot be verified, count the block as unclassified for the split. It can still contribute to pooled accuracy.

Within each stratum, plot accuracy at the next four **valid choices** in the same block, skipping intervening no-choice or manual-reward attempts as usual. At each position show the blocks that reached it, contributing sessions and paired mice. Use the existing equal-session weighting within mouse and label and report the paired met-minus-unmet difference in percentage points. If testing whether that difference changes with anchor reward, prespecify the direct within-mouse contrast between strata and its correction family before examining the split results.

## Open questions

These topics remain deferred following the held-out comparison.

- **Optional stationary-performance simulation.** This could illustrate how shared events alone produce apparent separation. Draw two independent sets of block records per mock session from one fixed distribution per mouse. Keep each block's reward history, side, TTS and choice sequence together. Refit and classify on the first set, then compare group differences on that set and the second set over repeated draws. Shuffling finished labels would remove the link being studied. Independent draws lose the original task sequence and serial dependence, so the exercise cannot estimate the actual bias in this cohort.
- **Estimator sensitivity.** Earlier comparisons with session-conditional M3 found only two or three label changes at each tested SD ceiling. Agreement under the current IQR rule is still open. A pooled fit could link mice's labels and compromise independence of their contrasts. MAD cutoffs and interaction sensitivity to swapping the reference side also remain deferred.
- **Mixed-model prediction.** Buffered CV may never be needed. In the interleaved design, the training block following a held-out block can use its rewards. Holding out contiguous stretches reduces such overlap. Omitting the adjacent original training block on each side also separates boundary information. This addresses a different question from the held-out behavioral comparison and is not a prerequisite for it. WAIC remains deferred.
