# Epoch-trained choice decoding

Test whether a decoder trained around choice reads out chosen side better at that time than equally sized earlier and later training epochs. Use all eligible ordinary choices, PFC and HPC separately, 100-ms unsmoothed bins, all manually labeled good units, and the four existing evaluation groups. The experimental unit for the cross-session display is one recording session of CT026.

## Running the analysis

Run from the repository root. Supply the reviewed Figures 1-6 session manifest to reuse its full-window predictions. The batch command takes the reviewed Figures 7-8 cohort manifest, which supplies both the session list and those reference manifests.

```bash
uv run python -m src.neural_analysis.presentation_figures.run_epoch_session --session-metadata "$SESSION_METADATA" --reference-manifest "$PRESENTATION_MANIFEST"
uv run python -m src.neural_analysis.presentation_figures.run_epoch_batch --cohort-manifest "$PRESENTATION_COHORT_MANIFEST" --output-root "$COHORT_OUTPUT_ROOT"
uv run python -m src.neural_analysis.presentation_figures.export_figures --manifest "$EPOCH_MANIFEST" --output-dir "$FIGURE_DIRECTORY" --theme light
```

Both computation commands accept `--dry-run` and `--rerun`. Each prints its resulting manifest path. The saved-results presentation view can open a session or cohort epoch manifest directly.

## Scientific contract

Use 20 half-open bins in [-1.0, +1.0) s relative to the recorded choice. The reference is the existing all-trial, full-window, all-unit 100-ms choice decoder. Each new decoder gets four supervised bins per training choice.

| Training epoch | Seconds from choice | Zero-based training bin indices | Test bins |
| --- | --- | --- | --- |
| Pre-choice | [-0.8, -0.4) | 2, 3, 4, 5 | 0 through 19 |
| Choice-centered | [-0.2, +0.2) | 8, 9, 10, 11 | 0 through 19 |
| Post-choice | [+0.4, +0.8) | 14, 15, 16, 17 | 0 through 19 |

1. Use the presentation preparation contract for simultaneous coverage, known choice labels, original trial IDs, ordered units and five whole-block folds. Use its existing overlap purge for the entire two-second evaluation window. Keep identical train/test choice IDs across epochs within each fold. Regions share the same held-out choices.
2. Convert counts (choice, bin, unit) from spikes/bin to Hz by dividing by 0.1 s. Fit one fixed L2 logistic decoder per region, fold and training epoch. Pass the four bins separately, each with weight 1/4, so every training choice has weight one. Fit scaling and variable-unit selection on those same training observations. Apply the fixed transform and classifier to all 20 bins of the held-out choices.
3. At every test bin, classify each held-out choice once. Pool out-of-fold predictions by original choice, then calculate balanced accuracy (mean left and right recall) overall and for correct rewarded, omission and incorrect choices. Preserve below-chance scores. Return the existing unavailable reason if either true class is absent or required predictions are missing. Store eligible and predicted counts.
4. The primary timing comparison is within session, region and evaluation group. For each decoder, take the arithmetic mean of the four **bin-wise balanced accuracies** at indices 8-11. Require all four. Show centered minus pre-trained and centered minus post-trained differences in percentage points on exactly those test bins. The full-window decoder is an additional reference; it saw 20 bins per training choice. Keep the two pre-zero and two post-zero test points visible on the time curves. Post-choice bins can include reward and movement. These descriptive comparisons establish generalization of the fitted readout; they cannot by themselves identify the cause of a decoding difference.

## Implementation

- **Preparation.** Extend `presentation_figures/preparation.py:prepare_choices` with an optional selection of the existing window keys to bin. Preserve the current default. The epoch-only runner needs only `(REGIONAL_WINDOW_S, 100)`. In a fresh joint computation pass the existing prepared tensor directly. Old regional archives contain predictions and summaries; reconstruct the neural input once per session from aligned spikes for the new fits.
- **Computation.** Add `presentation_figures/epoch_decoding.py` with a fixed epoch table and `compute_epoch_decoding(prepared)`. Use `decoding.fit_readout(..., dimensions=(0,))`, `predict_readout` and `score_choices`. For a bin score pass a one-bin slice to the scorer; passing four bins would average probabilities before classification and estimate a different quantity. Keep cohort aggregation and plotting out of the fold loop. No new dependencies, PC sweep or hyperparameter search.
- **Reference.** Load the reference probabilities and bin scores from the named session's `regional.npz`, filtered to choice, all-trial training, all units and 100 ms. Verify sources, unit IDs, class order, bin edges, eligible trial IDs and fold IDs against the current preparation. If the reference is absent or incompatible, compute just the full-window all-unit choice fit on the same folds (10 additional fits per session) and record that provenance. Never run the full Figures 1-8 pipeline to obtain this reference.
- **Outputs.** Save `epoch_decoding.npz` with named arrays or tables. Include out-of-fold probabilities (region, training epoch, choice, test bin, class) with region names, class order, trial/row IDs, fold IDs and bin edges; fold training/test support and reasons; bin scores keyed by region, epoch, test bin and evaluation group with left/right counts; and the planned timing comparisons. Record reference origin, masks or group membership, parameters, units, axis order, analysis version and source identities in the archive. Keep reference curves with the session scores so rendering is source-independent.
- **Execution and reuse.** Add dedicated single-session and batch module entry points beside the current presentation runners. Accept session metadata, an optional reference manifest, dry run and explicit rerun. For the four-session batch, read the reviewed cohort roster and its exact session manifests, preserve roster order, and run sessions in separate processes with bounded numerical-library threads. Use the existing archive writer and manifest-last convention in a separate timestamped epoch-analysis run directory. Its identity includes relevant neural/behavior inputs, epochs, binning, model/scaling version and reference identity. Reuse compatible results. Snapshot scripts, log timing and support, and write a short scientific summary. Keep epoch runs distinct in discovery so an old presentation reader cannot mistake one for a complete Figures 1-6 run.
- **Cohort and delivery.** Collect the small score and contrast tables from session archives, keyed by session ID. Produce session and cohort Matplotlib figures through the same rendering functions for PNG export and Streamlit. Add an epoch-decoding group to the saved-results view with explicit epoch-run discovery; existing presentation manifests remain readable. Rendering changes only require a new export.

## Figures

1. **Time curves.** PFC and HPC rows; overall, correct rewarded, omission and incorrect columns. Plot the three epoch-trained curves and the full-window reference on identical axes with a choice-time marker and a 50% chance line. Print class support. The pilot displays a single session. For the cohort show the equal-weight pointwise median on a common supported session roster across compared models, indicate support out of four, and include named session panels. Preserve gaps where support is absent.
2. **Paired near-choice scores.** Plot one connected set of four near-choice scores per session and region, with overall as the primary panel and the three subgroup comparisons as companions. Report centered-minus-pre and centered-minus-post differences computed within each session before summarizing. Four sessions from one mouse support a descriptive replication check.

## Tests and acceptance

Write and commit failing pytest tests before each production slice.

1. Pin exact bin boundaries, the choice-aligned zero edge and Hz conversion. Selective preparation must match the existing regional counts, choice IDs and block splits, while skipping unrelated binning.
2. Check one unit of weight per training choice, one fit per region/fold/epoch, and 20 held-out predictions per eligible choice per decoder. Perturb held-out data and out-of-epoch training bins; the fitted parameters must remain unchanged. Verify block isolation and full-window overlap purging.
3. Hand-score a fixture where averaging bin accuracies differs from scoring averaged probabilities. Verify subgroup masks, class order, missing classes/predictions, support counts and paired contrasts.
4. Match the full-window-only fallback numerically to the existing regional decoder's all-unit choice branch. A compatible saved reference avoids refitting. Changed source/fold identities invalidate reuse.
5. Verify archival round trips, cache identity, interrupted-run discovery, headless PNGs, saved-result routing and cohort weighting with uneven trial counts and one unsupported subgroup. Run existing regional regressions.
6. Run the real pipeline on seeded synthetic sessions. Plant a choice-related activity pattern near zero that differs from the flanking patterns. Check a centered-decoder advantage on held-out blocks, plus a stable-pattern control that generalizes across epochs. Use generous, deterministic acceptance margins. On August 28 check fold/group counts against the reviewed regional archive, timing alignment, matched reference, runtime and readable panels. Review the pilot before running August 3, 4 and 10 and exporting the four-session cohort.

**Cost.** Three epochs x two regions x five folds gives 30 new fits per session, or 120 for the reviewed cohort when references are available. Each fit evaluates all bins and groups. Process one session per worker; reuse the prepared rates across epochs. Measure actual runtime and peak memory on the pilot.
