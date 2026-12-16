# Held-out context-switch comparisons and robustness checks

## Live handoff

| Field | Current state |
| --- | --- |
| 2026-12-16 | Both milestones passed. The lead verified the descriptive robustness report. No process is active. |
| Scope | [Milestone 1](#milestone-1-held-out-comparisons) delivers the held-out comparison and figures. [Milestone 2](#milestone-2-descriptive-robustness) follows review of those results and uses saved evidence only. |
| Figure theme | The user selected light mode for the CT024 pilot. |
| Reports | The [cohort summary](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/SUMMARY.md) and [robustness summary](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/SUMMARY.md) contain the results. |
| Source of decisions | [Held-out design](context_switch_pval_spec.md#circularity-and-held-out-blocks), [robustness](context_switch_pval_spec.md#robustness-of-the-performance-group-comparisons), [design guide](SoftwareDesign.md) and [paired inference record](context_switch_paired_inference_plan.md). |

## What the first report should answer

When a mouse meets the criterion on one part of a session, does its behavior differ on other blocks? Measure the difference in choice probabilities (met minus unmet) in percentage points using `fitted_primary` version 1.

Lead with **five-fold held-out** results alongside the whole-session reference and five-fold shared-block results. Within each split the shared and held-out portions use the same label. Their difference can reflect shared events, changing support or time within session. It cannot quantify circularity alone.

Run each design once. Ten folds and first-half classification versus second-half evaluation are sensitivity checks. Defer latency, alternative rules, stable-session filtering, simulation, further resampling and mixed-model changes. Do not test differences between designs.

## Working agreement

- **Ownership.** The Sol lead handles scientific review, commits, communication and experimental runs. Assign one package at a time with at most one active worker.
- **Tests first.** The worker writes tests using existing Rscript fixtures and synthetic data. The lead reproduces RED and commits tests alone before authorizing implementation. Review changes, rerun new and affected suites, refactor while GREEN and commit implementation separately.
- **Handoff.** Update the table and [ledger](#implementation-ledger) at assignment, RED, GREEN, interruption, pilot review and cohort acceptance. Record date, owner, files, commands and results, commits or pending edits, active job, output path, issues and next action. On resume check Git and running jobs against the ledger.
- **Design.** Use existing R packages and top-level functions in `src/Rcode/`. Document types, table keys, row meaning, units and returns. Use data frames and named lists. Keep I/O, paths and parallelism in runners. Preserve existing interfaces and output columns.

## Inputs and reuse

Resolve paths under `/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/`.

| Input | Use |
| --- | --- |
| `sac_tts/sac_tts_2026-11-08_195003_cohort` | Verify all three historical SHA-256 pins before calling [read_tts_cv_cohort()](../src/Rcode/run_tts_cv.R). Use `audit.csv` for original blocks, `blocks.csv` for 13,552 eligible TTS rows and `session_paths.csv` for 216 sessions across nine mice. |
| `context_switch_choice_comparison/context_switch_choice_comparison_2026-12-15_114539` | Whole-session reference. Read metadata, `choice_counts.rds`, `mouse_estimates.rds` and the referenced classification run's `labels.rds`. No whole-session refits. |
| Two trial files per selected session | The [manifest](../src/Rcode/context_switch_choice_counts.R) gives paths under `dirname(input_csv)` for `<session>_<outcome>_trials.csv`. It lacks detail hashes for all 432 files. Record current SHA-256 digests for selected files. |
| `tts_session_classification/tts_session_classification_2026-12-14_201957/figures/session_order/tts_session_classification_2026-12-15_114538` | **Milestone 2 only.** Read nine shifts from `session_order_summary.rds`. |

Verify [completion markers](../src/Rcode/run_context_switch_choice_comparison.R), consumed file hashes, rule version and roster ownership. Establish full-roster identities before scoping label and detail checks to one exact session ID or the cohort. Never substitute live TTS data, historical tuning folds or whole-session labels for split inputs.

## Milestone 1. Held-out comparisons

### H0. Baseline and source review - Sol lead

Set `R_LIBS_USER` per the [R README](../src/Rcode/README.md). Record R, glmnet and ggplot2 versions. From the checkout root run `Rscript --vanilla src/Rcode/tests/<name>.R` for each suite.

- `test_block_residual_modeling`, `test_tts_criterion`, `test_tts_session_classification`, `test_tts_session_classification_expanded`.
- `test_context_switch_choice_counts`, `test_context_switch_choice_summaries`, `test_context_switch_choice_runner`, `test_context_switch_choice_report`, `test_tts_session_order`.

Record existing failures. Check source pins, schemas and dependencies. Review [trial production](../src/behavior_analysis/switch_persistence.py) and the linked R modules before editing.

### H1. Assign blocks and recover choices - Sol worker

**Tests first in `test_context_switch_heldout_blocks.R`**

- Check 60 blocks, uneven stretches, odd halves, shuffled rows, eligibility gaps, first and last stretches and an ineligible successor. Require original IDs, disjoint portions, one evaluation per block per K and unchanged reward history.
- Cover both outcomes and directions, opening blocks, rapid switches, excluded trials, anchor-only blocks, zero support and valid choices with missing TTS.
- Reject missing detail, duplicate included positions and unmatched contributing blocks. Delete a wholly excluded block from each synthetic detail table separately. Coverage must fail even when choice totals match.
- Reject disagreements in previous side, current side, switch direction or the frozen TTS side, including a case where whole-session counts still agree.

**Execution order in `context_switch_heldout_blocks.R`**

1. **Load.** The runner reads each detail file once and attaches mouse and full session from the manifest. Join on those keys and `block_ix`. Never join on `trial_cur_block` or row number. Retain unmatched rows for validation. Preserve inclusion flags, sides, positions and exclusion reasons.
2. **Validate before filtering.** Accuracy detail must cover every frozen block, including exclusions. Use one consistent `correct_side` per block in original order. Persistence detail must cover exactly the blocks where that side changed from the preceding block. For each persistence block, verify `previous_context_side`, `current_context_side` and `switch_direction` against the preceding and current accuracy sides. Where a frozen eligible TTS row exists, verify its `side` against the accuracy detail. Log and omit the [three extra terminal blocks](context_switch_pval_spec.md#coverage-before-refitting) only after confirming neither outcome contributes there. Stop on unexplained mismatches.
3. **Assign.** In `assign_heldout_blocks(audit)`, order unique `block_ix` values and retain `row_id` and predecessor. Number positions 1 through N. End stretch j at `floor(j * N / K)`. For the chronological split classify on the first `floor(N / 2)` positions. Save portion, fit eligibility and reason by session, design, fold and block.
4. **Select.** Apply TTS eligibility after assignment. Exclude classification rows with held-out predecessors from fitting only. For choices, `prepare_block_choices()` parses logical flags and selects `include_trial_in_session_metric` before interpreting position or success. Preserve original contexts across boundaries.
5. **Count.** In `count_split_choices()`, allow one included observation per block and position. Save successes and blocks for combined and both directional strata (27 cells per portion). Only verified empty cells get zeros. Reconcile unsplit counts to the reference and shared plus held-out counts to unsplit totals for every split, including failed fits.

| Outcome | Position | Success | Stratum |
| --- | --- | --- | --- |
| Persistence | `choice_trial_after_switch`, 1-4 | `stay`. First switch counts as zero, then stop. | `switch_direction` |
| Accuracy | `choice_trial_after_first_correct`, 0-4 | `correct`. First correct is anchor 0. | `correct_side` |

**Boundary example.** In [60 blocks](context_switch_pval_spec.md#one-fold-from-start-to-finish), fold 2 of five holds out 13-24. Position 25 remains available for shared choices. Excluding it and the opening block leaves at most 46 fit rows. Position 26 retains 25's rewards.

**Known exceptions.** CT016 May 14, 2026 (`block_ix = 82`) and May 22 (`block_ix = 89`) have invalid frozen TTS but valid choices inside the audit. Exclude both from fitting. Count one and two stays respectively, each followed by a switch, plus the accuracy anchors only.

### H2. Fit one label per split - Sol worker

**Tests first in `test_context_switch_heldout_fits.R`**

- **Eligibility.** Test nine versus ten rows, constant TTS, missing side, reward variation on one side, failed fits and unrounded cutoffs. Support supplied only by held-out rows must never rescue a fit.
- **Leakage.** Change held-out TTS, choices and rewards, including the successor's lag. Scores may change. Training keys, penalty, features and label must agree.
- **Parity.** Compare a nontrivial fit to the additive `lambda.min` row of `fit_criterion_session()` on identical ordered rows and inner folds.
- **Reproducibility.** Check pilot versus batch and serial versus parallel results.

In `context_switch_heldout_fits.R`, pass `fit_split_label()` the split key, assignment counts, eligible classification rows and seed.

1. **Eligibility.** Enforce ten rows after exclusions before calling [criterion_fit_eligibility()](../src/Rcode/tts_criterion.R), whose minimum is five. Compute `criterion_side_support()` per side from retained rows alone. Require varying TTS, both sides and varying rewards within at least one side.
2. **Seed.** Sort the full roster by mouse and session before scoping or dispatch. Use `seed = 12345 + i - 1` for one-based session index i. For every split, reuse that seed with [make_block_cv_folds()](../src/Rcode/block_residual_modeling.R) to generate ten balanced shuffled inner folds on retained rows in original order.
3. **Fit.** Use [build_criterion_design() and summarize_criterion_fit()](../src/Rcode/tts_criterion.R) with `fit_block_glmnet_cv()`. Fit only `rewards_plus_side`, right reference, alpha 0.5, `lambda.min`. Use classification rows alone for standardization, penalty path, tuning and fitted residuals.
4. **Classify.** Extract the primary decision from [classify_tts_session()](../src/Rcode/tts_session_classification.R) for both callers. Preserve existing ownership and prediction checks. Apply `tts_primary_session_rule()` to unrounded `average_reward_slope` (B, choices per reward), `average_intercept` (A, choices) and `residual_iqr` (choices). Require `abs(B) < 0.5`, `A <= 4` and `IQR <= 3`.

Save one row per mouse, session, design and fold for both outcomes and portions. Include assigned and eligible counts, boundary exclusions, seed, lambda, features, flags, label, warnings and failure reason. Save inner assignments by row ID. Insufficient, failed or nonfinite fits are unavailable. Malformed joins or designs stop execution.

### H3. Pair within folds and test across mice - Sol worker

**Tests first in `test_context_switch_heldout_summaries.R`**

- Cover unequal session sizes, changing or unavailable labels, missing groups, differing mouse IDs, zero retention versus undefined persistence and sparse choice 4.
- Check 2/5 versus 3/5, 4/10 versus 5/10 and 0/1 versus 1/1. The vector `(-8, NA, -14, -10, -12)` gives -11 points.
- Verify empty contrasts, ties at the tolerance after RDS reload, both corrections with a missing row and whole-session runner parity.

**Averaging fixture.** Paired differences for one mouse in percentage points follow the nested support of real choices.

| Folds | Choice 1 | Choice 2 | Choice 3 | Choice 4 | Within-fold average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, 2 and 3, each | 0 | 0 | 0 | 0 | 0 |
| 4 and 5, each | 20 | 20 | 20 | Unavailable | Unavailable |
| Mouse estimate | 8 | 8 | 8 | 0 | **0** |

The three complete folds give **0 points**. Averaging position estimates would give 6. Remove choice 4 from fold 3 as well and only choices 1-3 pass the coverage minimum.

**Calculation in `context_switch_heldout_summaries.R`**

1. **Sessions.** Call [summarize_context_switch_choices()](../src/Rcode/context_switch_choice_summaries.R) once per design, fold and portion across the scoped roster. Supply one label per session and reattach split identifiers afterward. Retain full session ID, mouse, label, outcome, stratum, position, measure, counts, proportion and contribution status. Zero blocks leave a choice proportion undefined. With a positive start and no remaining blocks, retention is zero.
2. **Mouse within fold.** For combined sides, average supported sessions equally within group. Pair by mouse, outcome and position. Compute `D = 100 * (met - unmet)`. Average choices only within complete mouse-folds. Preserve eligible individual choices and supported fold IDs per contrast.
3. **Mouse across folds.** Weight supported folds equally. Require 3/5, 5/10 or the single chronological split. Record missing estimates with reasons. Average both group means over the same paired folds per mouse, then weight mice equally. Pair retention separately. Never pool blocks, average p-values or treat folds as independent mice.
4. **Cohort.** Extract the complete-choice calculation and ten-row inference loop from [the existing RDS entry point](../src/Rcode/context_switch_choice_summaries.R) for both paths. Preserve its interface. Test one finite final D per eligible mouse per contrast.

Follow the [inference contract](context_switch_pval_spec.md#statistical-methods-and-column-key) and [numerical rules](context_switch_pval_spec.md#numerical-rules-for-choice-comparisons). Retain ten rows per design and portion, even without pairs. Save n, mean, pointwise 95% t interval, paired `d_z`, paired t and exact signed-rank results, historical sign fields and failure reasons.

**Paired t with Holm is primary.** Save raw, Holm and Bonferroni values for t and Wilcoxon separately by design, portion, method and outcome. Keep family size five including missing contrasts. Apply the same coverage minimum to choice 4 as to choices 1-3. Retain supported estimates and flag sparse support. Use only complete folds for the four-choice average. Anchor and retention are descriptive.

### H4. Run, save and resume - Sol worker

**Tests first in `test_context_switch_heldout_runner.R`**

- Exercise both entry points through H1-H3 on synthetic data without order or robustness inputs. Check scope, source keys, dry run, worker parity and archived scripts.
- Change detail files and fit settings. Check interrupted runs, reuse and explicit rerun. Reload saved tables and reproduce contributor IDs and plotted means.

Follow the [criterion runner](../src/Rcode/run_tts_criterion.R). Both scripts take `--cohort-dir`, `--choice-run`, `--output-root` and optional `--dry-run` or `--rerun`. Dry run validates without writes.

- `run_context_switch_heldout.R` requires `--session-id`.
- `run_context_switch_heldout_batch.R` loads the cohort once and dispatches the same session function. Default `--workers` to available cores capped by scope. Run 16 splits serially per session with one numerical thread per worker.

| Level | Save | Reuse when these match |
| --- | --- | --- |
| Session | Versioned RDS under `dirname(input_csv)/context_switch_heldout/`. Keep original block IDs and boundaries, exclusions by outcome, anchor and follow-up support, split and inner-fold maps, features, labels, flags and counts. Omit full glmnet objects. | Session key, frozen and detail hashes, seed, split and fit settings, rule, analysis and source versions, R and glmnet versions |
| Cohort or pilot | Verified session index, whole-session counts and labels with flags, session estimates, mouse-fold means, paired support, mouse differences and inference. Save full-precision RDS and review CSVs. | Session results, scope, reference digests and aggregation code |

Use external `context_switch_heldout/context_switch_heldout_YYYY-MM-DD_HHMMSS/`. Include metadata, units, parameters, scripts, log and `SUMMARY.md`. Verify keys, counts and hashes before publishing `complete.rds` last. Skip incomplete runs, reuse intact session results and preserve prior outputs on rerun. Figures and robustness need no separate caches.

### H5. Render both figure types - Luna worker, Sol review

**Tests first in `test_context_switch_heldout_report.R`.** Render both figures, mouse panels and a single-session diagnostic from synthetic saved tables. Check axes, direction, SD versus CI, support, missing cells, anchor, retention, captions and the zero-versus-six example. Render again without refitting or overwriting.

Use archived `plot_context_switch_heldout.R --run-dir <completed-run>` with the [existing plotting conventions](../src/Rcode/plot_context_switch_choice_comparison.R). Write a dated figure directory. Confirm the theme before plotting, with light mode as the default. Use readable PNGs and captions naming the comparison, support and primary result.

Use the same three comparisons in both figures. Show the whole session, five-fold shared blocks and five-fold held-out blocks.

- **Behavioral curves.** Align three columns with consistent met and unmet colors. Show persistence at choices 1-4, retention beneath it and accuracy at anchor 0 and choices 1-4. Shade one sample SD across paired mouse means using each measure's support. Omit SD below two mice. Mark the anchor as descriptive.
- **Effect estimates.** Show met minus unmet in percentage points for each choice and the saved four-choice average, with a zero line, pointwise 95% t intervals and paired n. Mark unavailable cells.

Include descriptive five-fold held-out curves and differences per mouse with session and fold support. Add ten-fold and chronological estimates to the comparison table with effect sizes, intervals and p-values. Identify paired t with Holm as primary. Summarize magnitude, direction, sparse support and limitations. A single session gets only a split and count diagnostic.

### Milestone 1 acceptance - Sol lead

**Synthetic and pilot**

- [x] Rerun affected and new suites. Verify hand calculations, missingness and corrections from RDS. Inspect both synthetic figures and mouse panels. Exercise archived scripts.
- [x] Run H4 and H5 for `CT024_2026-06-09_143852`. Verify 62 original blocks, 60 TTS rows, 31/31 halves, [original fractions](context_switch_pval_spec.md#verification-session) and a met whole-session label.
- [x] Check 16 split labels, 32 portion grids and 60 unpaired inference rows. Show fit keys, exclusions, inner folds, label changes, choice 4 support and count reconciliation.
- [x] Present the pilot and **wait for user approval before the cohort run**.

**Cohort**

- [x] Reproduce the [input coverage preview](context_switch_pval_spec.md#coverage-before-refitting) before interpreting refits, including median eligible rows, empty choice-4 counts and CT021 May 21 folds 2-4. Expect 1,077/1,080 five-fold, 2,160/2,160 ten-fold and 211/216 chronological sets to pass.
- [x] Reconcile 5,832 original count cells, 135 met and 81 unmet sessions, 90 mouse differences and ten reference rows. Require exact IDs, counts and ties. Compare unrounded values within `1e-10` absolute error.
- [x] Account for 3,456 split labels and 60 new inference rows. Use split labels for inference. Explain coverage changes from the preview. Inspect failures, paired IDs and fold support. Report choice-4 support and any unavailable contrasts under the stated coverage minima.
- [x] Review cohort and mouse figures. Verify curve gaps equal mean D at each choice and averages use complete folds. Confirm reuse, record results and paths, and present the report before milestone 2.

## Milestone 2. Descriptive robustness

### R1. Review the saved comparisons - Sol worker, Sol lead review

After milestone 1 review, run `context_switch_robustness.R --run-dir <completed-cohort-run> --order-run <saved-order-report>`. Verify both inputs and common primary membership. Use H4 tables, indexed RDS files and saved order shifts only. Keep splits, fits and labels fixed.

**Tests first in `test_context_switch_robustness.R`**

- Cover an influential mouse, fewer than two pairs, equal counts with differing IDs, identical membership, insufficient fold overlap, empty intersections and repeated sessions.
- Test unavailable labels, changed flags, repeated trials per excluded block and omissions removing a group's last session. Run the synthetic report without live trials or the fitter.
- Verify that the four-session omission recomputes mean differences and support from the saved counts and labels and reports only descriptive results.

Implement the [four descriptive checks](context_switch_pval_spec.md#robustness-of-the-performance-group-comparisons) as separate functions with a thin script entry point.

#### 1. Mouse influence

For each whole-session and five-fold held-out contrast, omit one final mouse difference at a time and average the rest. Repeat for recorded-order shifts in session positions. Require two pairs. Save n, omitted ID, full and reduced means, range, largest absolute change and corresponding mouse, and any shift to or across zero.

#### 2. Support and membership

Show distinct sessions, blocks by position, starting and remaining blocks, folds and paired mice. Flag single-session or single-block estimates. Separate repeated fold appearances from distinct sessions.

Compare paired IDs across whole-session and held-out designs. Within each design compare shared and held-out mouse IDs and each mouse's supported folds. **Skip matching when IDs agree.** Otherwise intersect folds within design first, reapply coverage minima and compare common mice. Report original and matched means and lost IDs. Empty intersections are unavailable.

#### 3. Incomplete blocks

Count [exclusions](context_switch_pval_spec.md#could-incomplete-blocks-change-the-picture) once per block and reason with denominators by mouse and whole-session group. Use original boundaries, actual context changes and anchored follow-up.

Keep all sessions in the main run. Separately omit the four identified CT016/CT017 sessions together by verified full ID. Use the descriptive steps of H3 with the saved whole-session and five-fold counts and labels. Recompute pairing, fold coverage and mean differences, including the four-choice averages. Report only the original and omission estimates, their changes and contributing support. Note the loss of early exposure.

#### 4. Label stability

For five and ten folds separately report per-session met, unmet and unavailable counts, fraction met, agreement with the whole-session label and changed conditions. Use valid fits as denominators. Leave rates undefined without valid fits. Count sessions with both labels per mouse. Show chronological labels separately. Overlapping fits measure split sensitivity.

### Milestone 2 acceptance - Sol lead

- [x] After synthetic review, reproduce the [three omission ranges](context_switch_pval_spec.md#does-any-one-mouse-drive-the-effect) to displayed precision. Verify 154 invalid TTS blocks across the cohort. Of these, 84 were final blocks and all 70 nonfinal cases came from the four early sessions.
- [x] Compare membership before and after omissions. Distinguish projected from actual coverage. Check conditional matching and unchanged retained labels.
- [x] Save diagnostics, input identities, scripts, log and scientific summary in a new dated report directory. Record paths, discrepancies and review status in the ledger. Preserve milestone 1 outputs.

## Implementation ledger

- **2026-12-16, planning.** Draft prepared against the revised spec and existing R paths. H0 awaits implementation approval. No experimental runs or code changes.
- **2026-12-16, review.** Retained deterministic session seeds. Added both figure types, block coverage checks, split-only side support, contributor IDs and a corrected complete-fold test. Moved all robustness analyses and the order-report dependency to milestone 2. Next action is H0 after implementation approval.
- **2026-12-16, editorial review.** Condensed instructions and acceptance checks. Scientific decisions unchanged. No implementation started.
- **2026-12-16, H0.** The lead reran all nine baseline suites with the README library path. All passed with R 4.6.2, glmnet 4.1.10 and ggplot2 4.0.1. All three frozen SHA-256 pins and both reference markers matched. The frozen inputs held 13,922 original blocks and 13,552 eligible rows across 216 sessions. Verified both CT024 trial files and the archived choice counts. No experimental refit has started.
- **2026-12-16, H1 assignment.** The lead assigned only `test_context_switch_heldout_blocks.R` to the worker, using the H1 block assignment, side validation and count contracts. The lead will verify RED and commit those tests before releasing H1 implementation.
- **2026-12-16, H1 RED.** The lead reproduced the missing block implementation failure with the focused Rscript command and committed the synthetic tests alone in `446c752e`. The worker now owns the block module.
- **2026-12-16, H1 GREEN.** The lead and worker passed `test_context_switch_heldout_blocks.R` and `test_context_switch_choice_counts.R`. The lead independently validated the pilot session and each of the three known extra terminal blocks without fitting or writing outputs. Each session reconciled all 864 split count cells. The block module is in `946785b8`.
- **2026-12-16, H2 assignment.** The worker owns `test_context_switch_heldout_fits.R` for fit eligibility, boundary leakage, parity with whole-session fitting on identical rows and fold determinism. The lead will reproduce RED before releasing the split fitting module.
- **2026-12-16, H2 RED.** The lead reproduced the missing split fit failure with the focused Rscript command and committed only the synthetic tests in `b2e39f4d`. The worker now owns split fitting and the shared primary decision.
- **2026-12-16, H2 GREEN.** The synthetic fixture originally had constant rewards within each side. Corrected that fixture in `284780fc` with its assertions intact. The worker and lead passed the split fit, primary classification and expanded classification suites. The worker also passed the block and legacy criterion suites. Split fits were invariant to changed held-out inputs and the successor reward lag. The split fit module and shared rule decision are in `ab9c37db`.
- **2026-12-16, H3 assignment.** The worker owns the paired-summary tests for coverage, weighting, complete folds, inference and parity. The lead will reproduce RED before releasing the aggregation code.
- **2026-12-16, H3 RED.** The lead reproduced the missing summary implementation failure and committed only the paired-summary tests in `181195ee`. The worker now owns the split summaries and the shared whole-session inference code.
- **2026-12-16, H3 GREEN.** The lead and worker passed the held-out summary and legacy choice summary, runner and report suites. The complete-fold fixture returned 0 points, with the alternative position calculation returning 6. The lead reproduced all ten archived whole-session results and 90 mouse differences to `1e-12`. The shared inference and split aggregation are in `f1233aa8`.
- **2026-12-16, H4 assignment.** The worker owns the runner tests for scoped inputs, both entry points, saved artifacts and reuse. The lead will reproduce RED before releasing the analysis runners.
- **2026-12-16, H4 RED.** The lead reproduced the missing runner failure and committed only the runner tests in `86816f28`. The worker checked that the four synthetic sessions reconcile and fit with the intended labels. The worker now owns the single-session and batch runners.
- **2026-12-16, H4 GREEN.** The worker and lead passed `test_context_switch_heldout_runner.R`, including archived CLI replay, serial and parallel parity, interrupted publication recovery and isolated invalidation after a trial file changed. The implementation is in `b0c6f7a1`. The historical CT024 dry run exited 0 with seed 12536 and 16 splits. It matched the independently counted fit support of 46-48 blocks in five folds, 52-54 in ten folds and 30 in the first half. No experimental fit has started.
- **2026-12-16, H5 assignment.** The report worker owns the synthetic renderer tests for cohort curves and effects, individual mouse displays, and the single-session diagnostic. The lead will verify RED and later review both synthetic report scopes in light mode.
- **2026-12-16, H5 RED.** The lead reproduced the missing renderer failure and committed only the figure tests in `a76bf10c`. The report worker now owns the archived figure renderer.
- **2026-12-16, H5 GREEN.** Corrected the synthetic plot fixture to match the saved runner schema in `0792262d`. The lead completed the renderer in `42d0ee0b` and verified all five new and nine baseline R suites. Both synthetic scopes rendered from their archived scripts. Inspected the cohort curves, cohort effects, mouse panels and single-session diagnostic. The latter showed aligned block assignments and choice-4 counts.
- **2026-12-16, CT024 pilot.** The lead ran the [single-session runner](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_013100/scripts/src/Rcode/run_context_switch_heldout.R) against the frozen cohort and approved choice reference, then invoked the [archived renderer](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_013100/scripts/src/Rcode/plot_context_switch_heldout.R). The [verified report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_013100/SUMMARY.md) reproduced all original choice counts. The lead independently reconciled all 32 portion grids and checked the split boundaries, training keys, inner folds and run and session SHA-256 hashes. All 16 split fits met criterion, agreeing with the whole-session label. The 60 split inference rows had zero mouse pairs. Five-fold held-out choice-4 support by fold was 3, 0, 0, 0 and 2 blocks for previous-side choice and 4, 4, 3, 4 and 3 blocks for accuracy. The [light-mode diagnostic](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_013100/figures/heldout_figures_2026-12-16_013120/pilot_split_counts.png) is ready for review. No cohort refit has started.
- **2026-12-16, pilot approval.** The user approved proceeding to the full cohort. The lead began the read-only input coverage check.
- **2026-12-16, cohort coverage.** The lead reproduced all three pre-fit eligibility totals, median fit sizes and empty choice-4 counts before refitting. The batch processed 216 sessions from nine mice using 24 session workers. The pilot result was reused. Three five-fold and five chronological splits fell below the ten-row minimum. In the chronological split of `CT017_2026-04-16_151502`, the first-half fit had eleven eligible rows. Inner fold 5 contained the single nonzero TTS, leaving constant training TTS for that inner fit. The split label is unavailable with the recorded glmnet error. Final fit counts were 1,077 five-fold, 2,160 ten-fold and 210 chronological. The preview and actual results had the same paired mouse and fold membership. All nine mice contributed to every contrast. Five-fold held-out choice-4 counts were zero in 47 fitted session splits for previous-side choice and four for accuracy. Each paired mouse-fold at this position had at least three contributing sessions per group.
- **2026-12-16, cohort verification.** The lead independently reconciled the 5,832 original count cells and every split's count partitions, verified 216 result hashes, and reproduced the 90 whole-session mouse differences and ten reference rows within `1e-10`. Recomputed all 60 split contrasts from saved counts and labels, including complete-fold four-choice means, pointwise intervals, exact signed-rank probabilities and corrections. Verified that curve gaps match inference and the shared and held-out portions have identical paired mouse-fold IDs. The five-fold four-choice means for previous-side choice were -14.06 percentage points for the reference, -14.78 for shared blocks and -12.63 for held-out blocks (held-out paired t Holm p = .002024, exact Wilcoxon Holm p = .019531). Accuracy differences were +5.11, +4.80 and +3.83 percentage points (held-out paired t Holm p = .048878, exact Wilcoxon Holm p = .097656).
- **2026-12-16, cohort figures and publication.** Corrected overlapping fold-count labels in individual mouse figures, with RED test `d693afce` and verified renderer `592cff23`. The focused renderer and runner suites passed. Republished using all 216 existing session results. The canonical tables were identical and all 37 final publication hashes matched. The [cohort summary](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/SUMMARY.md), [inference table](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/split_inference.csv) and [figure directory](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_heldout_2026-12-16_081947/figures/heldout_figures_2026-12-16_082016) are ready for review. Milestone 2 awaits that review.
- **2026-12-16, R1 assignment.** The user approved Milestone 2 after reviewing the cohort results. The lead verified the held-out and recorded-order completion markers, common membership and all 216 indexed session results. The affected held-out summary, held-out runner, whole-session choice summary and order suites passed. The worker owns `test_context_switch_robustness.R`. The lead will reproduce RED before releasing implementation.
- **2026-12-16, R1 RED.** The lead reproduced the missing robustness module failure and committed only the synthetic tests in `f934f09d`. The worker now owns implementation of the saved-data checks and report.
- **2026-12-16, R1 GREEN.** The focused synthetic Rscript and five regressions passed. An archived synthetic CLI replay reproduced every table without live trial files or model fitting. The fixture correction in `a30617c7` selects the intended persistence rows from the two planned outcomes. The saved-data implementation is in `8be2d93f`. The verified label-stability summary update is in `2f69d7ac`, following the test in `c3fbc648`.
- **2026-12-16, R1 verification.** The lead ran the descriptive CLI on the verified held-out cohort and recorded-order report. Independent arithmetic reproduced all 21 leave-one-mouse-out summaries, all 30 four-session omission effects, all 90 membership checks and 320 split-label changes. All three reference influence ranges matched the spec. The actual results retained the same nine paired mice on all contrasts and all 45 five-fold mouse-folds after omitting the four sessions. The report used actual split labels throughout. The pre-fit coverage projection remains recorded separately in the spec. All 70 nonfinal invalid TTS blocks had no valid correct choice before the block ended. Four-choice held-out previous-side choice changed from -12.63 to -12.74 percentage points after the four-session omission. Held-out accuracy changed from +3.83 to +4.29 points. The updated [dated report](/home/matt/Documents/EXPERIMENTS/contextProjectData/cross_mouse_analysis/context_switch_heldout/context_switch_robustness_2026-12-16_083901/SUMMARY.md) preserved every previously published descriptive table exactly. Verified all input and publication hashes. No model refit or new inference was performed.
