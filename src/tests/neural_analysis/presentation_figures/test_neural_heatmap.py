"""Heatmaps preserve ranked units and reproduce reviewed means bin for bin."""
import numpy as np
import pytest

from src.tests.neural_analysis.presentation_figures.test_replays import replay_source


def test_unit_rows_match_saved_means_and_reject_changed_counts(replay_source):
    from src.neural_analysis.presentation_figures.neural_heatmap import attach_units, render_heatmaps
    from src.neural_analysis.presentation_figures.replays import compute_replays
    from src.neural_analysis.presentation_figures.neural_replay import reconstruct
    saved = reconstruct(replay_source, compute_replays(replay_source), "ideal_transition", (2, 3))
    fields = attach_units(replay_source, saved)
    static, interactive = render_heatmaps(fields, "synthetic", "light")
    assert len(static) == len(interactive) == 4
    fig = next(iter(interactive.values()))
    assert any("PFC" in a.text and "Left" in a.text for a in fig.layout.annotations)
    saved["activity"].loc[saved["activity"].mean_z.notna(), "mean_z"] += 1
    with pytest.raises(ValueError, match="mean"):
        attach_units(replay_source, saved)


def test_compressed_behavior_context_gap_and_reward():
    """A gap switch lands on the boundary; a logged pump keeps its 200 ms latency."""
    import pandas as pd
    from src.neural_analysis.presentation_figures.neural_heatmap import behavior_strip
    trials = pd.DataFrame(dict(trial_id=[1, 2, 3], choice_elapsed_s=[2., 8., 11.],
                               choice=[0, 1, 1], context=[0, 1, 1], outcome=[1, 2, 0],
                               delivery_elapsed_s=[2.2, np.nan, 12.5]))
    events = pd.DataFrame(dict(event=["context"]*2, elapsed_s=[0., 4.], label=["right","left"]))
    strip = behavior_strip(trials, events, 20)
    assert list(zip(*strip["context"])) == [(0,0),(20,0),(20,1),(40,1),(40,1),(60,1)]
    np.testing.assert_allclose(strip["delivery"], [12])
    np.testing.assert_array_equal(strip["rewarded"], [10,50])
    np.testing.assert_array_equal(strip["unrewarded"], [30])
