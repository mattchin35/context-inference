"""Pooled epoch-specific choice readouts on the existing regional validation folds."""

import numpy as np
import pandas as pd

from . import decoding
from .preparation import PreparedChoices, REGIONS, REGIONAL_WINDOW_S
from src.neural_analysis.population_decoding.targets import TARGET_NAMES

KEY = (REGIONAL_WINDOW_S, 100)
EPOCHS = {"pre": (2, 6), "center": (8, 12), "post": (14, 18), "full": (0, 20)}
TARGETS = ("choice", "context")
VERSION = "epoch-decoding-v2"


def compatible_reference(prepared: PreparedChoices, tables: dict, meta: dict, target: str = "choice") -> dict | None:
    """Validate saved regional tables against prepared rows, sources and bin edges in s.

    Return per-region (eligible choice, bin, right/left class) probabilities and
    fold support, or None if the reviewed archive describes different inputs.
    """
    if target not in TARGETS:
        raise ValueError(f"Unsupported epoch target: {target}")
    column = TARGET_NAMES.index(target)
    window = prepared.windows[KEY]
    rows = window.row_positions
    rows = rows[prepared.targets.valid[rows, column]]
    if (meta.get("session_id") != prepared.session_id or meta.get("sources") != prepared.meta["sources"]
            or meta.get("unit_ids") != prepared.unit_ids or meta.get("probe_roles") != prepared.probe_roles
            or not np.array_equal(meta.get("fold_ids"), prepared.fold_ids)):
        return None
    classes = tables["classes"].query("target == @target").sort_values("class_id")
    if tuple(classes.class_name) != prepared.targets.class_names[column] or list(classes.class_id) != [0, 1]:
        return None
    result = {}
    for region in REGIONS:
        selected = "region == @region and target == @target and regime == 'all' and width_ms == 100"
        saved = tables["probabilities"].query(selected).sort_values(["row_position", "bin_index"])
        expected = dict(row_position=np.repeat(rows, 20),
                        trial_id=np.repeat(prepared.trials.cur_trial.to_numpy()[rows], 20),
                        true_class=np.repeat(prepared.targets.values[rows, column], 20),
                        fold_id=np.repeat(prepared.fold_ids[rows], 20),
                        bin_index=np.tile(np.arange(20), len(rows)),
                        bin_left_s=np.tile(window.bin_edges_s[:-1], len(rows)),
                        bin_right_s=np.tile(window.bin_edges_s[1:], len(rows)))
        if any(not np.array_equal(saved[name], values) for name, values in expected.items()):
            return None
        folds = tables["folds"].query(selected).set_index("fold_id")
        if sorted(folds.index) != [s.fold_id for s in window.splits]:
            return None
        result[region] = (saved[["p_0", "p_1"]].to_numpy().reshape(len(rows), 20, 2), folds)
    return result


def compute_epoch_decoding(prepared: PreparedChoices, reference: dict | None = None, *, target: str = "choice") -> dict:
    """Decode binary choice or context from prepared spikes/bin. Return named archive fields.

    Probabilities have axes (region, training epoch, eligible choice, test bin,
    right/left class). Score rows give single-bin balanced accuracy as fractions.
    Epoch bounds index half-open bins. All epochs share the same purged folds.
    """
    if target not in TARGETS:
        raise ValueError(f"Unsupported epoch target: {target}")
    column = TARGET_NAMES.index(target)
    window = prepared.windows[KEY]
    positions = window.row_positions
    valid = prepared.targets.valid[positions, column]
    labels = prepared.targets.values[positions, column]
    blocks = prepared.trials.cur_block.to_numpy()[positions]
    rows = positions[valid]
    probabilities = np.full((2, len(EPOCHS), len(rows), 20, 2), np.nan)
    folds, scores = [], []
    for r, region in enumerate(REGIONS):
        units = prepared.unit_ids.get(region, ())
        rates = window.counts[region] / .1 if region in window.counts else None
        for e, (epoch, (first, stop)) in enumerate(EPOCHS.items()):
            use_saved = epoch == "full" and reference is not None
            predicted = np.full((len(positions), 20, 2), np.nan)
            for split in window.splits:
                train = split.train_indices[valid[split.train_indices]]
                test = split.test_indices[valid[split.test_indices]]
                if use_saved:
                    reason = reference[region][1].loc[split.fold_id, "reason"]
                elif rates is None:
                    reason = prepared.unavailable.get(region, "joint_regional_counts_unavailable")
                elif not len(test):
                    reason = "no_eligible_test_choices"
                else:
                    fit = decoding.fit_readout(rates[train, first:stop], labels[train], units, (0, 1), (0,))
                    reason = fit.reason
                    if fit.models:
                        predicted[test] = decoding.predict_readout(rates[test], units, fit)[0]
                support = {f"{part}_blocks_{side}": len(np.unique(blocks[indices[labels[indices] == code]]))
                           for part, indices in (("train", train), ("test", test))
                           for code, side in enumerate(prepared.targets.class_names[column])}
                folds.append(dict(region=region, epoch=epoch, fold_id=split.fold_id, n_train=len(train),
                                  n_test=len(test), n_purged=int(valid[split.purged_indices].sum()), reason=reason, **support))
            values = reference[region][0] if use_saved else predicted[valid]
            probabilities[r, e] = values
            for group in decoding.GROUPS:
                mask = prepared.condition_masks[group][rows]
                group_probs = values[mask]
                for b, (left, right) in enumerate(zip(window.bin_edges_s[:-1], window.bin_edges_s[1:])):
                    score = decoding.score_choices(group_probs[:, b:b+1], labels[valid][mask])
                    n_right, n_left = score["class_counts"]
                    scores.append(dict(session_id=prepared.session_id, region=region, epoch=epoch, group=group,
                                       bin_index=b, bin_center_s=(left+right)/2, n_right=n_right, n_left=n_left,
                                       **{k: score[k] for k in ("balanced_accuracy", "reason", "n_eligible", "n_predicted")}))
    scores = pd.DataFrame(scores)
    return dict(scores=scores, contrasts=timing_contrasts(scores), probabilities=probabilities,
                folds=pd.DataFrame(folds), regions=REGIONS, epochs=tuple(EPOCHS), bin_edges_s=window.bin_edges_s,
                row_positions=rows, trial_ids=prepared.trials.cur_trial.to_numpy()[rows],
                fold_ids=prepared.fold_ids[rows], true_class=labels[valid], classes=prepared.targets.class_names[column],
                groups=decoding.GROUPS, group_masks=np.stack([prepared.condition_masks[g][rows] for g in decoding.GROUPS]))


def timing_contrasts(scores: pd.DataFrame) -> pd.DataFrame:
    """Return near-choice mean bin accuracies and paired differences in percentage points per group."""
    keys = [key for key in ("session_id", "region", "group") if key in scores]
    centered = scores.loc[scores.bin_index.between(8, 11)]
    bins = centered.pivot(index=[*keys, "epoch"], columns="bin_index", values="balanced_accuracy")
    means = bins.reindex(columns=range(8, 12)).mean(axis=1, skipna=False).unstack("epoch")
    for epoch in ("pre", "post"):
        means[f"center_minus_{epoch}_pp"] = 100 * (means.center - means[epoch])
    return means.reset_index()


def common_medians(scores: pd.DataFrame) -> pd.DataFrame:
    """Median single-bin accuracy (fraction) on sessions supporting all four compared models."""
    keys = ["region", "group", "bin_index"]
    wide = scores.pivot(index=[*keys, "session_id"], columns="epoch", values="balanced_accuracy")
    wide = wide.reindex(columns=list(EPOCHS))
    wide.loc[wide.isna().any(axis=1), :] = np.nan
    grouped = wide.groupby(level=keys)
    medians = grouped.median().reset_index()
    medians["n_sessions"] = grouped["center"].count().to_numpy()
    return medians.melt(id_vars=[*keys, "n_sessions"], var_name="epoch", value_name="balanced_accuracy")
