# Revision plan for the context-switch scientific specification

## Live handoff

**2026-12-16.** Revision 3 is complete in the [scientific specification](context_switch_pval_spec.md). The held-out results precede the worked fold example, and the engagement plan precedes the technical reference. A second reading clarified timing, exclusions and test roles. The engagement trial-count audit is complete. Engagement effect estimates and tests are planned.

## Revision 3. Bring the engagement plan forward and shorten repeated methods

1. **Give the next analysis a direct entry point.** Keep the opening whole-session and held-out findings. Add a link labeled "Planned engagement analysis" to the opening guide. Place engagement after the completed robustness results and before the technical reference. Give the remaining-work list its own short section.
2. **Organize engagement around the comparison.** Open with the question in seconds: does the same mouse choose faster on criterion-met days? Use one table to identify the primary, six secondary and descriptive measures alongside their trial definitions. State the common unit once. Keep the trial-count table separate as observed evidence of support. Put the inclusion rule, the two labeled exclusion counts and the adjacency rule together. Describe the within-session omission-minus-reward subtraction once.
3. **Give shared methods one home.** State the session-to-mouse averaging order and met-minus-unmet direction briefly where readers need them. Link to the statistical reference for the paired tests, effect sizes and corrections. Keep the family sizes beside each analysis: five per choice outcome, one for primary engagement and six for secondary engagement. End engagement with one paragraph specifying the figure and companion count table.
4. **Lead completed checks with their findings.** In held-out scoring, keep the explanation of why separate blocks address shared events. Give the results before the detailed fold walkthrough. In robustness, lead with the observed omission ranges and agreement in all 90 membership checks. Put the conditional matching procedure in the technical reference. Retain the CT024 example distinguishing persistence from retention and the explanation of why each mouse supplies one independent difference.
5. **Verify the edit.** Check thresholds, units, signs, family sizes, table values, internal anchors and incoming links. Confirm that a reader can identify the completed findings, the engagement endpoints and the two types of excluded trial from the opening guide and the engagement section. Use "correct but unrewarded choice" when defining reward omission and "excluded session" when discussing session-omission checks.

### December 15 handoff (historical)

**2026-12-15.** Revisions 1 and 2 are complete in the [scientific specification](context_switch_pval_spec.md). The whole-session results, planned held-out comparisons, robustness checks and technical reference now have separate sections. Verified the CT024 examples, ten choice contrasts, 90 mouse differences, recorded-order results, early-session labels, links and tables against the saved records. No analysis code, fits or reports changed.

The next step is implementation planning for the [held-out comparison](context_switch_pval_spec.md#circularity-and-held-out-blocks). The [coverage preview](context_switch_pval_spec.md#coverage-before-refitting) used whole-session labels. Repeat the membership check after refitting and compute matched estimates only where IDs differ. Compare performance rules last.

## Revision 2. Make the evidence and the next analyses easy to distinguish

The spec has grown to about 8,000 words. Much of the material under "Open questions" now describes settled decisions. A reader should be able to find the current result, understand its main limitation and see exactly how the planned analyses address it. Keep the scientific detail available in the same document.

### 1. Give the document a clear reading order

| Reader's question | Editorial change |
| --- | --- |
| What did we find? | Keep the opening questions, cohort and effect estimates. Label them as exploratory whole-session results. Add a short linked guide to the results, planned checks and technical reference. |
| How was each result calculated? | Keep the criterion, choice definitions, CT024 examples and mouse-level averaging together. Place the results table near the brief explanation of effects and tests. Move the detailed Holm calculation, numerical rules and column key to the reference, with links from the results. |
| Why might the groups differ? | Follow the limitations of the whole-session results directly with the planned circularity and robustness sections. Give each its own main heading. Identify which checks address shared observations and which address dependence on particular mice or sessions. |
| Why were these methods chosen? | Group model evidence, threshold history, seven rule definitions, count verification and dated coverage checks in the reference. Keep the distinction between the seven available labels and the single rule used for choice inference. |
| What remains open? | Keep the work sequence short. Separate deferred ideas from agreed analyses. Leave the comparison of performance criteria last. |

### 2. Explain one held-out fold from start to finish

Use the existing 60-block illustration throughout. For example, in fold 2 of five, positions 13-24 supply the held-out choices. The other 48 positions form the classification portion. Position 25 takes its reward count from position 24, so at most 47 positions remain for the fit before other exclusions. Distinguish original block positions, eligible regression rows and observations contributing at a particular choice. Label the example as hypothetical.

Show the whole-session, shared-block and held-out comparisons together. The last two use one fold-specific label and score different blocks. Then explain how to form each mouse's four-choice average inside a complete fold, average supported folds within that mouse and test one value per mouse. Keep the existing missing-fold example. Put the 3/5, 5/10 and single chronological split requirements beside it.

Use a compact table to distinguish completed mixed-model prediction CV, inner elastic-net tuning and planned outer behavioral evaluation. Name the unit held out and the quantity estimated in each. State explicitly that five and ten folds each run once. Keep the whole-session, five-fold, ten-fold and chronological estimates separate.

### 3. Consolidate the robustness discussion

Organize each check around the concern, the comparison and the limit on interpretation. Keep the observed leave-one-mouse-out ranges and four early sessions visible. Explain why omitting those sessions also removes early exposure. Describe the membership check once, with matched estimates conditional on different IDs. Keep label stability across folds distinct from disagreement across rules.

Combine the two coverage previews into one dated section. Use the ten-fold example to explain how 270 session splits can have no persistence observations at choice 4 while all nine mice still have paired support under whole-session labels. State that actual coverage after refitting is pending. Keep excluded fits, zero contributing blocks and unavailable estimates distinct.

### 4. Review before handoff

- Verify the examples, thresholds, denominators, inference families and status of each analysis against the current spec and linked records. Flag scientific ambiguities separately. Preserve the original results and the history of the change in primary test.
- Check internal links and incoming links from the criterion and Stage 3A plans. Preserve referenced headings or update the links together.
- Read the main sections without opening another file. Confirm that a reader can explain which observations set a label, which supply the outcome, why nine mice remain nine observations and which conclusions await refitting. Remove duplicate explanations and check the final diff for accidental changes to decisions.

## Revision 1 record

The three passes below were completed before the held-out design was agreed. They document the earlier edit. The current spec governs all later scientific decisions.

## What readers should learn

A scientist should be able to explain what earned a session its label, which blocks contributed to a plotted point, and how nine mice produced a p-value. Lead with those questions. Keep the current methods together, then give the evidence behind the decisions and the limits on interpretation. Use the December 15 verified reports as a dated example so the definitions remain useful for future cohorts.

## Pass 1. Rewrite the main explanation in reading order

1. **What was compared?** Open with the two behavioral questions and the direction of every change, criterion-met minus criterion-unmet. Define a paired mouse as one with usable estimates in both groups for the comparison in question. Give the frozen cohort size (216 sessions, nine mice, 135 met and 81 unmet). Describe a session's performance on that day. A mouse can return to the unmet group on a later day.
2. **How does a session meet the criterion?** Define TTS as the number of behavioral choices before the first correct choice, with zero for an immediate switch. Explain the three features of the independent additive elastic-net fit at `lambda.min` in everyday terms. The reward slope measures sensitivity to the preceding block, the equal-side intercept estimates TTS at zero previous rewards, and residual IQR describes the middle half of the deviations from the fit. Show units, an example of extrapolation, and all three unrounded `fitted_primary` v1 boundaries together. Require `abs(B) < 0.5`, `A <= 4` and `residual IQR <= 3`. Distinguish missing evidence from failing a condition.
3. **Which choices count?** Put persistence and accuracy side by side with their start, numerator, denominator, exclusions and stopping rule. Preserve the actual switch requirement, manual-reward exception, within-block limits, partial windows and opening-block eligibility for accuracy. Show how an old/new/old sequence contributes 1, 0, then no further persistence data. The first correct choice anchors accuracy at position 0. Only the next four valid choices enter inference.
4. **How should I read the figures?** Keep the June 9 CT024 count table here. At choice 4, persistence was 1/5 (20%) and retention was 5/60 (8.3%). Explain why a session with starting blocks but none left contributes zero retention and undefined persistence. Distinguish unavailable data from verified zero support. Explain that the individual-mouse shading shows SD across sessions and cohort shading shows SD across paired mice. Neither band is a confidence interval.
5. **How do choices become a paired comparison?** Combine direction counts within session at each position. Average available session proportions equally within each mouse and group. Pair groups separately for each outcome and position. Define `D_mk = 100 * (met proportion - unmet proportion)` in percentage points. Average mice equally. Explain why later positions can represent different blocks, sessions and mice, and why a single session can supply counts but no pair.

### Give the four-choice average its own subsection

Use the following as draft language immediately before inference.

> Each mouse contributes one number to the average comparison. First calculate its group difference at each choice. If all four differences are available, give each position one quarter of the weight, even when fewer blocks reach choice 4. This answers how much behavior differs at an equally weighted choice position. Pooling the block counts would give more influence to positions with more observations.
>
> Across CT024's 21 sessions, the accuracy differences were +14.36, +6.78, +5.60 and +5.08 percentage points. Their mean was +7.96 points. We repeated this calculation for each eligible mouse and tested the resulting nine mouse averages. The four position-specific p-values play no part in this calculation.

Show `D_m = (D_m1 + D_m2 + D_m3 + D_m4) / 4` and state that only the display is rounded. Explain that averaging the visible group gaps can give a different result if the paired mice change across positions. Identify this as the fifth contrast for each outcome.

## Pass 2. Explain the statistical evidence and its limits

- **Start with magnitude.** Explain the mean change, pointwise 95% t interval and paired Cohen's `d_z` using the same mouse differences. Describe the primary two-sided paired t-test of mean change, independence across mice and approximate normality of differences. Explain the secondary exact Wilcoxon signed-rank test of symmetry about zero and the historical sign test of direction. Retain the rules for ties, full precision and unavailable estimates in a short methods note.
- **Separate tests from corrections.** Give a small column key for primary `p_t_holm`, secondary `p_wilcoxon_holm`, raw and ordinary Bonferroni values, and legacy sign fields. Explain the two five-contrast Holm families, separately for each test. Preserve planned family sizes for unavailable tests. Use the accuracy example to show how the running maximum in Holm's procedure can give different raw p-values the same adjusted value.
- **Show the dated results.** Link the [verified reports](context_switch_paired_inference_plan.md#implementation-ledger). Give both four-choice changes with paired n, intervals, effect sizes and adjusted t and Wilcoxon results. Explain why the +5.11-point average accuracy difference does not establish a difference at each choice. For persistence (-14.06 points), describe the different pattern at choice 1 versus choices 2-4.
- **Keep exposure separate.** Each mouse contributes the difference between its two median recorded session positions. Explain the cohort mean shift (+9.17 positions), descriptive median and IQR, and single-test family. Recorded order approximates prolonged exposure. It cannot establish an exact training day.
- **State what the design can establish.** Near the main findings, use a TTS of 2 to show how the same first-correct event helps determine both the label and persistence. Discuss selection into later accuracy positions, calibration on this cohort and the December 15 change of primary test after reviewing sign results. Describe exploratory associations without attributing them to training.

## Pass 3. Consolidate the supporting evidence and verify

| Material to retain | Source to check |
| --- | --- |
| Frozen 13,552 eligible TTS blocks, source drift, reward lag, interleaved validation within known sessions, M3 prediction rationale and limits | [CV record](context_switch_TTS_CV_plan.md) and [block preparation](../src/Rcode/tts_data.R) |
| Why prediction and classification can disagree, additive versus interaction fits, penalty selection, support, threshold review and seven implemented rules | [Criterion plan](context_switch_criterion_plan.md) and [classification](../src/Rcode/tts_session_classification.R) |
| Choice eligibility, support, retention, pairing and complete-mouse averages | [Trial definitions](../src/behavior_analysis/switch_persistence.py), [collector](../src/Rcode/context_switch_choice_counts.R) and [summaries](../src/Rcode/context_switch_choice_summaries.R) |
| Test definitions, report fields and order statistic | [Paired inference](../src/Rcode/context_switch_paired_inference.R), [session order](../src/Rcode/plot_tts_session_order.R) and [Stage 3A record](context_switch_stage3a_plan.md) |

Replace completed instructions with findings and links to the implementation records. Consolidate rule definitions into one table. Identify the four rules used for the disagreement flag and the one rule used for choice inference. Keep the worked prediction-versus-classification example. Preserve the rationale for decisions while leaving commands, cache details and test logs in the plans.

End with open questions. Separate alternative-label choice comparisons, stationary-behavior simulation and possible disjoint calibration/evaluation from the optional buffered model CV check, which may never be needed. Keep WAIC, resampling and latency deferred.

**Acceptance.** Trace the pilot fractions, CT024 average and cohort estimates to the saved tables. Check all ten choice rows and the separate order result against the v2 reports. Verify strict versus inclusive thresholds, support changes and precision rules. Check incoming heading links from the criterion, Stage 3A and paired inference plans. Read the main explanation without following links. A reader should be able to reproduce the averaging order and identify the independent observations, primary p-value and main selection limitation. Flag any conflict between code and scientific intent for review. No refits, new tests, threshold decisions or report regeneration are needed.
