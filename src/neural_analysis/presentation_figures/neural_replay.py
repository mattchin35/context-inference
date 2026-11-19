"""Decoder-selected population means in held-out Figure 4 bins."""

import numpy as np
import pandas as pd

from src.neural_analysis.population_decoding.features import transform_unit_activity
from .decoding import Readout, PROBABILITY_COLUMNS
from .preparation import PreparedChoices


def group_activity(fit: Readout, rates_hz: np.ndarray, sizes: tuple[int, ...]):
    """Yield (requested size, class ID, ranked unit records, mean SD activity[choice,bin]).

    rates_hz has axes (choice, bin, original unit). Binary coefficients encode
    left log odds. Four-class preference is the contrast against the other three.
    """
    scaling = fit.scaling
    z = transform_unit_activity(rates_hz, scaling.unit_ids, scaling)
    retained = np.flatnonzero(scaling.retained_mask)
    coef = fit.models[0].coefficients
    scores = np.vstack((-coef, coef)) if len(coef) == 1 else (coef - coef.mean(axis=0)) * 4/3
    for code, preference in enumerate(scores):
        order = np.argsort(-preference, kind="stable")
        order = order[preference[order] > 0]
        for size in sizes:
            if type(size) is not int or size < 1:
                raise ValueError("Group sizes must be positive integers")
            selected = order[:size]
            members = []
            for rank, feature in enumerate(selected, 1):
                unit = retained[feature]
                members.append(dict(rank=rank, unit_id=scaling.unit_ids[unit], preference=preference[feature],
                                    coefficient=coef[0 if len(coef)==1 else code, feature],
                                    mean_hz=scaling.mean_hz[unit], scale_hz=scaling.scale_hz[unit]))
            values = z[..., selected].mean(axis=-1) if len(selected) else np.full(z.shape[:2], np.nan)
            yield size, code, members, values


def append_activity(tables: dict, identity: dict, fit: Readout, rates: np.ndarray,
                    sizes: tuple, tracks: list[dict]) -> None:
    """Append ranked units and (choice, bin) standardized means aligned to flat probability rows."""
    for k, code, members, values in group_activity(fit, rates, sizes):
        key = dict(**identity, group_size=k, class_id=code)
        tables["selection"].extend(dict(**key, **member) for member in members)
        for track, value in zip(tracks, values.ravel(), strict=True):
            timing = {n: track[n] for n in ("row_position","trial_id","bin_left_elapsed_s","bin_right_elapsed_s")}
            tables["activity"].append(dict(**key, **timing, n_units=len(members), mean_z=value))


def reconstruct(prepared: PreparedChoices, saved: dict, motif: str, sizes: tuple[int, ...]) -> dict:
    """Refit a saved padded excerpt; return its behavior, probabilities and selected-unit tables."""
    from .replays import _fit_tracks
    fields = {key: saved[key].loc[saved[key].motif.eq(motif)].copy()
              for key in ("episodes", "trials", "events", "held_out_blocks", "tracks")}
    tables = {"selection": [], "activity": []}
    fields["tracks"] = fields["tracks"].loc[fields["tracks"].width_ms.eq(100)]
    if fields["tracks"].empty:
        raise ValueError(f"No reviewed 100 ms probabilities for {motif}")
    _, rows = _fit_tracks(prepared, motif, fields["trials"].row_position.to_numpy(),
                          fields["held_out_blocks"].block_id.to_numpy(), widths=(100,), neural=tables, sizes=sizes)
    keys = ["region", "target", "row_position", "trial_id", "bin_left_elapsed_s", "bin_right_elapsed_s"]
    expected = fields["tracks"].set_index(keys).sort_index()
    actual = pd.DataFrame(rows).set_index(keys).sort_index()
    columns = list(PROBABILITY_COLUMNS[:4 if motif == "four_outcome" else 2])
    if not expected.index.equals(actual.index) or not np.allclose(expected[columns], actual[columns], atol=1e-8, rtol=1e-8):
        raise ValueError("Reconstructed probabilities differ from reviewed replay")
    return {**fields, **{k: pd.DataFrame(v) for k,v in tables.items()}}
