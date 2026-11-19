"""Decoder-selected neural replay contracts."""
from types import SimpleNamespace

import numpy as np
from src.neural_analysis.population_decoding.features import UnitScaling
from src.tests.neural_analysis.presentation_figures.test_replays import replay_source


def test_ranked_activity_uses_training_scale_and_retained_ids():
    from src.neural_analysis.presentation_figures.neural_replay import group_activity
    scaling = UnitScaling(tuple("abcde"), np.ones(5), np.arange(1, 6), np.array([1, 0, 1, 1, 1], bool))
    fit = SimpleNamespace(scaling=scaling, models={0: SimpleNamespace(coefficients=np.array([[-2, 3, 3, 0]]))})
    groups = list(group_activity(fit, np.array([[[2, 3, 7, 17, 21]]]), (1, 2)))
    found = {(size, code): (members, values) for size, code, members, values in groups}
    assert [m["unit_id"] for m in found[2, 1][0]] == ["c", "d"]
    assert found[1, 1][1].item() == 2 and found[2, 1][1].item() == 3
    assert [m["unit_id"] for m in found[2, 0][0]] == ["a"]


def test_reviewed_replay_regenerates_both_sizes_and_checks_probabilities(replay_source):
    from src.neural_analysis.presentation_figures.replays import compute_replays
    from src.neural_analysis.presentation_figures.neural_replay import reconstruct
    from src.neural_analysis.presentation_figures.replay_plotting import interactive_replays
    import pytest
    original = compute_replays(replay_source)
    fields = reconstruct(replay_source, original, "ideal_transition", (5, 10))
    assert set(fields["activity"].group_size) == {5, 10}
    plots = interactive_replays(fields, {}, {"session_id": "test"}, "light")
    assert sum("neural" in k for k in plots) == 4
    original["tracks"].loc[original["tracks"].width_ms.eq(100), "p_0"] = .123
    with pytest.raises(ValueError, match="probabilit"):
        reconstruct(replay_source, original, "ideal_transition", (5, 10))
