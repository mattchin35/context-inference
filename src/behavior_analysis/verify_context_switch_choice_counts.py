"""Reconstruct saved choice counts without modifying session files."""

import argparse
from pathlib import Path
import sys

import pandas as pd

from src.behavior_analysis.switch_persistence import (
    summarize_post_first_correct_accuracy,
    summarize_switch_persistence,
)


def verify_choice_counts(detail_path: Path, outcome: str) -> pd.DataFrame:
    """Return counts from one saved trial table.

    detail_path is a CSV path for one session. outcome is
    switch_persistence or post_first_correct_accuracy. Returns one row per
    observed stratum and choice position, with dimensionless integer
    successes and blocks. Choice positions start at one and zero respectively.
    """
    if outcome == "switch_persistence":
        summarize = summarize_switch_persistence
        side, group, position, success, value, first = (
            "switch_direction", "switch_group", "choice_trial_after_switch",
            "n_stay", "stay", 1,
        )
        sides = {"L_to_R", "R_to_L"}
    elif outcome == "post_first_correct_accuracy":
        summarize = summarize_post_first_correct_accuracy
        side, group, position, success, value, first = (
            "correct_side", "correct_group", "choice_trial_after_first_correct",
            "n_correct", "correct", 0,
        )
        sides = {"left", "right"}
    else:
        raise ValueError(f"Unknown choice outcome {outcome}")

    include = "include_trial_in_session_metric"
    types = {include: "boolean"}
    if outcome == "switch_persistence":
        types[value] = "boolean"
    detail = pd.read_csv(detail_path, dtype=types)
    required = {"block_ix", include, side, position, value}
    if not required.issubset(detail.columns) or detail[include].isna().any():
        raise ValueError("Trial detail is missing required fields or inclusion flags")
    eligible = detail.loc[detail[include]]
    indexes = pd.to_numeric(eligible[position], errors="raise")
    if (
        not eligible[side].isin(sides).all()
        or eligible[["block_ix", value]].isna().any().any()
        or not ((indexes >= first) & (indexes % 1 == 0)).all()
        or eligible.assign(**{position: indexes}).duplicated(["block_ix", position]).any()
    ):
        raise ValueError("Trial detail has invalid or duplicate included choices")
    return summarize(detail).loc[:, [group, position, success, "n_blocks"]].rename(
        columns={group: "stratum", position: "position", success: "successes", "n_blocks": "blocks"}
    )


def main() -> None:
    """Read an outcome and trial CSV path from argv and print the count CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcome", choices=("switch_persistence", "post_first_correct_accuracy"))
    parser.add_argument("detail_path", type=Path)
    args = parser.parse_args()
    try:
        result = verify_choice_counts(args.detail_path, args.outcome)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    result.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
