"""Saved-data displays of temporal generalization and paired near-choice accuracy."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .decoding import GROUPS
from .preparation import REGIONS

STYLES = {"pre": ("Pre   −0.8 to −0.4 s", "#3985c1", "-"),
          "center": ("Centered   −0.2 to +0.2 s", "#d06c1a", "-"),
          "post": ("Post   +0.4 to +0.8 s", "#39936f", "-"),
          "full": ("Full   −1 to +1 s", "#888888", "--")}


def render_epochs(fields: dict, session_ids: list[str], target: str = "choice") -> dict:
    """Return named Matplotlib figures from saved score/contrast tables in roster order.

    Horizontal time is seconds from choice. Vertical values are balanced accuracy in percent.
    """
    figures = {}
    if "medians" in fields:
        medians = fields["medians"].merge(fields["scores"][["bin_index", "bin_center_s"]].drop_duplicates(),
                                          on="bin_index", validate="many_to_one")
        figures["epoch_cohort_curves"] = _curves(medians, "Across-session median", len(session_ids), target)
    for session in session_ids:
        subset = fields["scores"].loc[fields["scores"].session_id.eq(session)]
        figures[f"epoch_curves_{session}"] = _curves(subset, session, None, target)
    figures["epoch_near_choice"] = _paired(fields["contrasts"], session_ids, target)
    if target != "choice":
        return {f"{target}_{key}": figure for key, figure in figures.items()}
    return figures


def _axes(title: str):
    """Return a Figure and (2 regions, 4 groups) axes with shared percent accuracy scale."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.985, bottom=.16, top=.79, wspace=.14, hspace=.28)
    fig.suptitle(title, fontsize=19, y=.975)
    for row, region in enumerate(REGIONS):
        for col, group in enumerate(GROUPS):
            ax = axes[row, col]
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.axhline(50, color=".55", lw=.9, ls=":")
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(group.replace("_", " ").capitalize(), pad=8)
            if col == 0:
                ax.set_ylabel(region + "\nBalanced accuracy (%)")
    return fig, axes


def _curves(scores: pd.DataFrame, title: str, roster_size: int | None, target: str):
    """Plot saved bin-wise scores or matched-session medians, returning one Figure."""
    fig, axes = _axes(f"{target.capitalize()} decoding across the trial  |  " + title)
    for row, region in enumerate(REGIONS):
        for col, group in enumerate(GROUPS):
            ax = axes[row, col]
            part = scores.loc[scores.region.eq(region) & scores.group.eq(group)]
            ax.axvline(0, color=".55", lw=1)
            ax.axvspan(-.2, .2, color=".5", alpha=.08)
            for epoch, (label, color, style) in STYLES.items():
                series = part.loc[part.epoch.eq(epoch)].sort_values("bin_index")
                ax.plot(series.bin_center_s, series.balanced_accuracy * 100, color=color,
                        ls=style, lw=1.7, marker=".", ms=4, label=label)
            if roster_size:
                lo, hi = int(part.n_sessions.min()), int(part.n_sessions.max())
                support = f"{lo}" if lo == hi else f"{lo}–{hi}"
                note = f"{support}/{roster_size} sessions"
            else:
                note = f"{part.n_left.iloc[0]} left · {part.n_right.iloc[0]} right"
            ax.text(.03, .04, note, transform=ax.transAxes, fontsize=10)
            ax.set_xlim(-1, 1)
            ax.set_xticks([-1, -.5, 0, .5, 1])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .928), ncols=4, frameon=False)
    fig.supxlabel("Time from recorded choice (s)", y=.076)
    fig.text(.5, .023, "Each point scores one held-out 100 ms bin. Shading marks the four near-choice bins. "
             "Dotted line marks 50% chance.", ha="center")
    return fig


def _paired(contrasts: pd.DataFrame, session_ids: list[str], target: str):
    """Plot session-level mean bin accuracies and annotate within-session differences in points."""
    fig, axes = _axes(f"{target.capitalize()} decoding within 200 ms of choice")
    positions = np.arange(4)
    for row, region in enumerate(REGIONS):
        for col, group in enumerate(GROUPS):
            ax = axes[row, col]
            part = contrasts.loc[contrasts.region.eq(region) & contrasts.group.eq(group)].set_index("session_id")
            for session in session_ids:
                values = part.loc[session, list(STYLES)].to_numpy(dtype=float) * 100
                ax.plot(positions, values, "o-", lw=1.4, ms=5, label=session)
            # Both descriptive contrasts use the same supported session roster.
            complete = part.dropna(subset=list(STYLES))
            if len(complete):
                a, b = complete[["center_minus_pre_pp", "center_minus_post_pp"]].median()
                note = f"{a:+.1f} / {b:+.1f} pp"
            else:
                note = "Unavailable"
            if len(session_ids) > 1:
                note += f"  ({len(complete)}/{len(session_ids)})"
            ax.text(.03, .04, note, transform=ax.transAxes, fontsize=10)
            ax.set_xticks(positions, ["Pre", "Center", "Post", "Full"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .928), ncols=min(4, len(session_ids)), frameon=False, fontsize=10)
    fig.supxlabel("Decoder training epoch", y=.078)
    fig.text(.5, .024, "Points average four held-out bin accuracies from −0.2 to +0.2 s. "
             "Labels give centered minus pre / centered minus post (median paired difference across sessions).",
             ha="center", fontsize=11)
    return fig
