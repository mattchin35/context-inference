# TTS mixed-model comparison | Codex handoff

**Primary question.** Given the other observed blocks from a session, which regression formula best predicts trials to switch (TTS) for a held-out block from that session? Compare M1–M7 on one shared, session-stratified fold assignment. Target 10 folds and report RMSE in trials. Keep M4 in the comparison and report its fit diagnostics.

## 1. Candidate models

Assume one record per eligible behavioral block, numeric `nRew`, and two sides. Verify the existing block-extraction rules, predictor names, side coding, reference level, and fitting package in the repository. Use one stable identifier for the recording session across the analysis. Below, `session_id` identifies a unique mouse–session pair even if different mice reuse a local `session` label.

```r
formulas <- list(
  M1 = TTS ~ nRew * side + (nRew * side | session_id),
  M2 = TTS ~ nRew + side + (nRew * side | session_id),
  M3 = TTS ~ nRew + side + (nRew + side | session_id),
  M4 = TTS ~ nRew + side + (nRew * side | mouse/session),
  M5 = TTS ~ nRew * side,
  M6 = TTS ~ nRew + side + (1 | mouse) + (nRew * side | mouse:session),
  M7 = TTS ~ nRew + side + (nRew + side | mouse) + (nRew * side | mouse:session)
)
```

| Model | Interpretation |
|---|---|
| M1 | The average reward-count slope may differ by side. Sessions can vary in baseline TTS, reward slope, side offset, and the reward-by-side interaction. |
| M2 | The average reward-count slope is common to both sides. Each session can still have its own side difference in slope, centered on zero across sessions. |
| M3 | Each session can have its own baseline, reward slope, and side offset. Within a session, the two sides share a reward slope. |
| M4 | Additive population effects. The baseline, reward slope, side offset, and interaction can all vary **between mice** and **between sessions within a mouse**. A mouse-specific slope difference can persist across its sessions. |
| M5 | One pooled ordinary linear regression. It estimates the population interaction and applies the same regression to every session. |
| M6 | Additive population effects and a mouse-specific baseline shared across its sessions. Each session can vary in all four terms, including the interaction. |
| M7 | As M6, with persistent mouse differences in the reward slope and side offset as well. Side differences in reward slope can vary at the session level. M4 also lets those differences persist at the mouse level. |

In M4, `(nRew * side | mouse/session)` expands to `(nRew * side | mouse) + (nRew * side | mouse:session)`. A single `|` allows correlations among the random coefficients within a grouping level. Preserve this specification. [lme4 model syntax and parameterization](https://cran.r-project.org/web/packages/lme4/vignettes/lmer.pdf)

### Planned paired comparisons

| Reference → candidate | What a predictive improvement would support |
|---|---|
| M5 → M1 | Using a known session’s intercept and slopes helps, with the same population interaction in both models. |
| M2 → M1 | A population-average interaction helps beyond the session interactions both models already estimate. |
| M3 → M2 | Allowing a session-specific side difference in reward slope helps when the population effects are additive. |
| M2 → M6 → M7 → M4 | Evaluate successive additions at the mouse level: a shared baseline, then reward-slope and side-offset differences jointly, then a mouse-specific reward-by-side interaction. |

## 2. Primary CV and feasibility checks

1. **Establish one analysis cohort.** Reuse the project’s definition of TTS, `nRew`, side, and eligible blocks, including the handling of a final block with no observed switch. Verify that the reward count uses the intended behavioral interval and that a block appears once. Apply a common missing-data rule before splitting so M5 scores the same observations as M1–M4 and M6–M7. Report exclusion counts and reasons.
2. **Check whether every session can participate in every fold.** Tabulate eligible blocks per session, sessions per mouse, and counts and distinct `nRew` values by session and side. Exact coverage requires **at least K eligible blocks in every session**. If 10 is infeasible, report the limiting sessions and largest feasible K for the full cohort (`min(10, min_blocks_per_session)`). K must be at least 2. Make K configurable and record the K used. Avoid silently dropping short sessions to achieve 10.
3. **Assign folds within each unique session.** In stable block-ID order, use a recorded seed (suggested default 0) and randomly allocate blocks as evenly as possible to folds 1…K within each session. Combine the assignments across sessions and save the resulting block-to-fold map. All seven models use that map. Validate that each block is held out exactly once, each session occurs in training and test in every fold, and within-session test counts differ by at most one. Session is the stratum. Balancing on TTS or requiring both sides in every test fold is unnecessary. Randomly interleaved blocks estimate within-session prediction across the observed time span. If adjacent blocks share observations or the intended task is temporal extrapolation, revisit the split explicitly.
4. **Check what the training data can estimate.** Verify fixed-effect design rank and side representation in each training fold. Flag sessions with one-sided observations or little variation in `nRew` within either side. These checks identify weak support for a session interaction; a sparse session can still contribute through partial pooling. Check the number of mice and repeated sessions per mouse for M4/M6/M7. Ten blocks per session guarantees fold coverage only.
5. **Fit once per candidate per training fold.** Fit mixed models jointly across the training data with `lme4::lmer()` and M5 with `stats::lm()`. Retain and record the existing ML/REML setting consistently for the mixed models. Holdout error can be compared under either choice. Estimate any data-dependent preprocessing from training rows and apply it to test rows.
6. **Predict using the trained session effects.** For the six mixed models, use `predict(fit, newdata = test, re.form = NULL, allow.new.levels = FALSE)`. This includes the known session effect and, in M4/M6/M7, the known mouse effect. For M5 use `predict(fit, newdata = test)`. All fitted effects must come from the current training fold. [lme4 prediction options](https://lme4.github.io/lme4/reference/predict.merMod.html)

**Optional secondary analysis.** Put entire sessions in the test fold to evaluate a new session. M1–M3 then use population means. M4/M6/M7 can use a mouse effect learned from its other training sessions while assigning zero contribution to the new session effect. In lme4 this can be implemented with `re.form = NULL, allow.new.levels = TRUE`. Verify which test mice are present in training; label entirely unseen mice separately if they occur. M5 predicts as usual. Report this analysis separately from primary within-session CV. [Mixed-model CV examples](https://gmonette.github.io/cv/articles/cv-mixed.html)

## 3. Scoring and outputs

For each out-of-fold block, store the observed TTS, predicted TTS, and squared error. Compute session MSE from **all its held-out blocks across folds**. The following summaries all use the same fits and predictions.

| Summary | Computation |
|---|---|
| Equal session (suggested primary) | Average session MSEs, then take the square root. |
| Pooled blocks | Average all block squared errors, then take the square root. |
| Equal mouse | Average session MSEs within each mouse, average those mouse values equally, then take the square root. |

For each planned contrast, calculate **paired improvement = reference MSE − candidate MSE** on the same observations. Positive values favor the candidate. Report RMSE in trials for interpretability and paired MSE improvements in trials² by session, with mouse IDs retained. Treat the ten overlapping training fits as CV splits when summarizing variability. If a model’s CV score is effectively tied, report the size and spread of the paired differences.

| Output | Minimum contents |
|---|---|
| Fold/cohort manifest | Stable block ID, mouse, session ID, fold, seed, requested/used K, counts and exclusions |
| Out-of-fold predictions | One row per eligible block × model, observed and predicted TTS, squared error, fold and group IDs |
| Comparison summary | RMSE under all three weightings, paired session improvements, prediction coverage |
| Fit diagnostics | Per model and fold: fit status, warnings, singular flag, affected grouping level(s), dropped fixed terms and missing predictions if any |

## 4. Singularity and fit failures

For numeric `nRew` and binary `side`, the full session structure estimates 10 distinct variance/covariance parameters. M2, M6, M7, and M4 each use that structure and add **0, 1, 6, and 10** mouse covariance parameters, respectively. If every mouse contributes only one session, mouse and nested-session variation in shared terms cannot be distinguished.

Record `lme4::isSingular(fit)` for each mixed fit. When flagged, inspect `lme4::rePCA(fit)` by grouping factor for near-zero component SDs and `lme4::VarCorr(fit)` for term-level SDs and correlations. A group can have a near-zero **linear combination** of effects even when every individual variance looks positive. Record the affected level as mouse, session within mouse, or both. A zero component alone does not identify a particular biological slope as absent. [Singularity](https://lme4.github.io/lme4/reference/isSingular.html) · [rePCA](https://lme4.github.io/lme4/reference/rePCA.html) · [VarCorr](https://lme4.github.io/lme4/reference/VarCorr.html)

Keep finite predictions from a converged singular fit and report its flag. For a convergence warning, follow the [optimizer retry and scoring rule](context_switch_pval_spec.md#how-should-cv-handle-a-convergence-warning). Report the warning even when every held-out block has a usable prediction. When a fit or prediction fails to yield scores, identify the affected folds and compare candidates on common block IDs. Preserve M4’s formula and record fit diagnostics on the final all-data refit as well. [lme4 convergence guidance](https://lme4.github.io/lme4/reference/convergence.html)

## 5. R package choices

- **Core:** `lme4` for the six mixed models and diagnostics; base R’s `stats` for M5 and prediction. A saved fold-ID column and a shared fit/predict loop suffice for the primary analysis. [lmer](https://lme4.github.io/lme4/reference/lmer.html) · [lm](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/lm.html)
- **Optional resampling support:** `rsample` provides stratified and grouped folds. Its default stratification can pool small strata, so verify the actual session-by-fold counts or assign folds explicitly. `group_vfold_cv()` is appropriate for the secondary whole-session holdout. The `cv` package has worked examples for case- and cluster-level validation of mixed models. [vfold_cv](https://rsample.tidymodels.org/reference/vfold_cv.html) · [group_vfold_cv](https://rsample.tidymodels.org/reference/group_vfold_cv.html) · [cv mixed-model vignette](https://gmonette.github.io/cv/articles/cv-mixed.html)

## Optional follow-up after primary review

The first run is complete with the shared interleaved folds. Buffered CV is secondary and may never be performed. Consider it only if choosing a formula would turn on a narrow gain, or if clustering of neighboring held-out residuals could plausibly explain the paired gain. Reporting a practical tie is a valid outcome. If pursued, score consecutive blocks with the immediately adjacent original blocks omitted from training. Compare the paired model gains on matched test rows and report training support. A general rise in RMSE alone does not distinguish the candidates.
