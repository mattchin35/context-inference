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
