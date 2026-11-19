"""Choice-epoch regressions using real folds, synthetic spikes and archived regional fits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.neural_analysis.presentation_figures import decoding, preparation, results

KEY = (preparation.REGIONAL_WINDOW_S, 100)


def test_epoch_training_only_sees_four_bins_of_training_choices(synthetic_presentation_session, monkeypatch):
    from src.neural_analysis.presentation_figures import epoch_decoding as epoch
    prepared = preparation.prepare_choices(synthetic_presentation_session, window_keys=(KEY,))
    full = preparation.prepare_choices(synthetic_presentation_session)
    assert set(prepared.windows) == {KEY}
    window = prepared.windows[KEY]
    np.testing.assert_allclose(window.bin_edges_s, np.arange(-10, 11) / 10, atol=1e-12)
    calls = []
    real_fit = decoding.fit_readout

    def record(rates, labels, units, classes, dimensions):
        assert dimensions == (0,)
        calls.append((units, rates.copy()))
        return real_fit(rates, labels, units, classes, dimensions)

    monkeypatch.setattr(decoding, "fit_readout", record)
    fields = epoch.compute_epoch_decoding(prepared)
    for region in preparation.REGIONS:
        counts = window.counts[region]
        np.testing.assert_array_equal(counts, full.windows[KEY].counts[region])
        actual = [rates for units, rates in calls if units == prepared.unit_ids[region]]
        assert len(actual) == 20
        for split in window.splits:
            for first, last in [(2, 6), (8, 12), (14, 18), (0, 20)]:
                expected = counts[split.train_indices, first:last] / .1
                assert any(np.array_equal(expected, observed) for observed in actual)
    assert fields["probabilities"].shape == (2, 4, len(window.row_positions), 20, 2)
    assert fields["scores"].shape[0] == 2 * 4 * 4 * 20
    assert set(fields["scores"].group) == set(decoding.GROUPS)


def test_stable_and_transient_choice_codes(synthetic_presentation_session):
    from src.neural_analysis.presentation_figures.epoch_decoding import compute_epoch_decoding
    prepared = preparation.prepare_choices(synthetic_presentation_session, window_keys=(KEY,))
    window = prepared.windows[KEY]
    labels = prepared.trials.action.to_numpy()[window.row_positions].astype(int)
    rng = np.random.default_rng(79)
    for region, counts in window.counts.items():
        counts[:] = rng.poisson(.3, counts.shape)
        pattern = np.broadcast_to(labels[:, None], counts.shape[:2]).copy()
        if region == "HPC":
            pattern[:, 8:12] = 1 - pattern[:, 8:12]
        counts[:, :, 0] += 8 * pattern
        counts[:, :, 1] += 8 * (1 - pattern)
    contrasts = compute_epoch_decoding(prepared)["contrasts"].query("group == 'overall'").set_index("region")
    for col in ["center_minus_pre_pp", "center_minus_post_pp"]:
        assert contrasts.loc["HPC", col] > 85
        assert abs(contrasts.loc["PFC", col]) < 5


def test_contrasts_require_four_binwise_scores():
    from src.neural_analysis.presentation_figures.epoch_decoding import timing_contrasts
    scores = pd.DataFrame([dict(region="HPC", group="overall", epoch=e, bin_index=b,
                                balanced_accuracy=v) for e, v in
                           [("pre", .5), ("center", .75), ("post", .25), ("full", 1.)]
                           for b in range(8, 12)])
    scores.loc[4, "balanced_accuracy"] = .25
    scores.loc[8, "balanced_accuracy"] = np.nan
    contrast = timing_contrasts(scores).iloc[0]
    assert contrast.center_minus_pre_pp == 12.5
    assert np.isnan(contrast.center_minus_post_pp)


def test_reviewed_reference_matches_fallback_and_validates_identities(synthetic_presentation_session, monkeypatch):
    from src.neural_analysis.presentation_figures import epoch_decoding as epoch
    from src.neural_analysis.presentation_figures.run_session import stage_metadata
    prepared = preparation.prepare_choices(synthetic_presentation_session, window_keys=(KEY,))
    monkeypatch.setattr(decoding, "PCS", (0,))
    heads = [decoding.decode_region(prepared, r, "choice", "all", 100) for r in preparation.REGIONS]
    tables = {k: pd.concat([h[k] for h in heads]) for k in ["probabilities", "scores", "folds"]}
    tables["classes"] = decoding.class_table(prepared)
    meta = stage_metadata(prepared, 0, "regional", "digest", "synthetic")
    reference = epoch.compatible_reference(prepared, tables, meta)
    assert reference is not None
    fallback = epoch.compute_epoch_decoding(prepared)
    calls = []
    real_fit = decoding.fit_readout

    def record(*args):
        calls.append(1)
        return real_fit(*args)

    monkeypatch.setattr(decoding, "fit_readout", record)
    reused = epoch.compute_epoch_decoding(prepared, reference)
    assert len(calls) == 30
    np.testing.assert_allclose(reused["probabilities"], fallback["probabilities"], equal_nan=True)
    pd.testing.assert_frame_equal(reused["scores"], fallback["scores"])
    assert epoch.compatible_reference(prepared, tables, dict(meta, sources=[])) is None
    tables["probabilities"].iloc[0, tables["probabilities"].columns.get_loc("fold_id")] = -8
    assert epoch.compatible_reference(prepared, tables, meta) is None


def test_synthetic_session_batch_render_reuse_and_discovery(synthetic_presentation_roster, tmp_path):
    from src.neural_analysis.presentation_figures.run_epoch_session import run_epoch_session
    from src.neural_analysis.presentation_figures.run_epoch_batch import run_epoch_batch
    from src.neural_analysis.presentation_figures.export_figures import export_figures
    paths = synthetic_presentation_roster[-2:]
    assert run_epoch_session(paths[0], dry_run=True)["manifest"] is None
    cohort = tmp_path / "reviewed"
    cohort.mkdir()
    roster = pd.DataFrame(dict(metadata=list(map(str, paths)), manifest=[None, None],
                               session_id=[p.parent.name for p in paths]))
    results.save_result(cohort / "cohort.npz", {"roster": roster}, {})
    manifest = results.complete_run(cohort, kind="cohort", identity="test", session_ids=list(roster.session_id),
                                    archives={"cohort": "cohort.npz"})
    run = run_epoch_batch(manifest, output_root=tmp_path / "combined", workers=2)
    assert [s["session_id"] for s in run["sessions"]] == list(roster.session_id)
    assert run_epoch_session(paths[0])["status"] == "reused"
    for item in [run, *run["sessions"]]:
        path = Path(item["manifest"])
        assert path in results.discover_runs(path.parent.parent, prefix="epoch_decoding")
        assert path not in results.discover_runs(path.parent.parent)
        assert json.loads(path.read_text())["session_ids"]
        files = export_figures(path, path.parent / "plots")
        assert len(files) >= 2 and all(p.read_bytes().startswith(b"\x89PNG") for p in files)


def test_common_support_median_weights_sessions_equally():
    from src.neural_analysis.presentation_figures.epoch_decoding import common_medians
    table = pd.DataFrame([dict(session_id=s, n_eligible=n, region="PFC", group="omission",
                               epoch=e, bin_index=9, balanced_accuracy=v)
                          for s, n, vals in [("A", 50, [.1]*4), ("B", 10, [.9]*4),
                                             ("C", 20, [.4, .4, np.nan, .4])]
                          for e, v in zip(("pre", "center", "post", "full"), vals)])
    median = common_medians(table)
    assert median.n_sessions.eq(2).all()
    assert median.balanced_accuracy.eq(.5).all()


def test_context_signal_and_action_signal_on_errors(synthetic_presentation_roster):
    """Synthetic right/left counts separate context from action on incorrect trials."""
    from src.neural_analysis.presentation_figures.epoch_decoding import compute_epoch_decoding
    prepared = preparation.prepare_choices(synthetic_presentation_roster[-1], window_keys=(KEY,))
    window = prepared.windows[KEY]
    for region, column in [("HPC", "state_int"), ("PFC", "action")]:
        code = prepared.trials[column].to_numpy()[window.row_positions]
        counts = window.counts[region]
        counts[:] = 0
        counts[:, :, 0] = 8 * code[:, None]
        counts[:, :, 1] = 8 * (1 - code[:, None])
    fields = compute_epoch_decoding(prepared, target="context")
    scores = fields["scores"].query("group == 'incorrect'")
    assert scores.loc[scores.region.eq("HPC"), "balanced_accuracy"].eq(1).all()
    assert scores.loc[scores.region.eq("PFC"), "balanced_accuracy"].eq(0).all()
    assert fields["folds"].train_blocks_left.min() > 0
    assert fields["folds"].test_blocks_right.min() > 0


def test_context_runner_labels_exclusion_and_cache(synthetic_presentation_session):
    from src.neural_analysis.presentation_figures.run_epoch_session import run_epoch_session
    from src.neural_analysis.presentation_figures.export_figures import export_figures
    report = run_epoch_session(synthetic_presentation_session, target="context")
    assert report["identity"] != run_epoch_session(synthetic_presentation_session, dry_run=True)["identity"]
    path = Path(report["manifest"])
    fields, meta = results.load_result(path.parent / "epoch_decoding.npz")
    assert meta["target"] == "context" and 2 not in fields["row_positions"]
    assert all("context" in p.name for p in export_figures(path, path.parent / "plots"))
