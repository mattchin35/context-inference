"""Run epoch decoding on the ordered sessions in a reviewed presentation cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.neural_analysis.population.run_session_timeline_batch import choose_worker_count
from . import epoch_decoding, results
from .run_epoch_session import run_directory, run_epoch_session


def run_epoch_batch(cohort_manifest: Path, *, output_root: Path, workers: int | None = None,
                    target: str = "choice", rerun: bool = False, dry_run: bool = False) -> dict:
    """Process reviewed session paths in order and publish saved scores, contrasts and equal-session medians."""
    started = perf_counter()
    data = json.loads(cohort_manifest.read_text())
    if data["kind"] != "cohort":
        raise ValueError("Expected a reviewed presentation cohort manifest.")
    fields, _ = results.load_result(cohort_manifest.parent / data["archives"]["cohort"], keys=("roster",))
    roster = fields["roster"]
    if list(roster.session_id) != data["session_ids"] or roster.session_id.duplicated().any():
        raise ValueError("Cohort roster and ordered session IDs must agree and be unique.")
    paths = list(map(Path, roster.metadata))
    refs = [Path(p) if pd.notna(p) and p else None for p in roster.manifest]
    action = partial(run_epoch_session, target=target, dry_run=dry_run, rerun=rerun)
    count = choose_worker_count(len(paths), workers)
    if count == 1 or dry_run:
        sessions = [action(path, ref) for path, ref in zip(paths, refs)]
    else:
        with ProcessPoolExecutor(max_workers=count, mp_context=get_context("spawn")) as pool:
            sessions = list(pool.map(action, paths, refs))
    ids = [s["session_id"] for s in sessions]
    if ids != data["session_ids"]:
        raise ValueError("Loaded sessions differ from the reviewed cohort roster.")
    report = dict(sessions=sessions, manifest=None, workers=count)
    if dry_run:
        return dict(report, status="dry-run")
    manifests = [s["manifest"] for s in sessions]
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(manifests).encode())
    identity = digest.hexdigest()
    cached = results.discover_runs(output_root, identity, prefix="epoch_decoding")
    if cached and not rerun:
        return dict(report, status="reused", manifest=str(cached[0]))
    tables = [results.load_result(Path(m).parent / "epoch_decoding.npz", keys=("scores", "contrasts"))[0]
              for m in manifests]
    scores = pd.concat([t["scores"] for t in tables], ignore_index=True)
    contrasts = pd.concat([t["contrasts"] for t in tables], ignore_index=True)
    directory = run_directory(output_root)
    output = dict(scores=scores, contrasts=contrasts, medians=epoch_decoding.common_medians(scores),
                  roster=pd.DataFrame(dict(session_id=ids, manifest=manifests)))
    results.save_result(directory / "epoch_decoding.npz", output, dict(producer="run_epoch_batch", seed=None,
                        target=target, version=epoch_decoding.VERSION, identity=identity, reviewed_manifest=str(cohort_manifest),
                        session_ids=ids, units=dict(balanced_accuracy="fraction", contrasts="percentage points"),
                        parameters=dict(epochs_bins=epoch_decoding.EPOCHS, width_ms=100)))
    (directory / "run.log").write_text(json.dumps(dict(report, elapsed_s=perf_counter()-started), indent=2))
    summary = contrasts.query("group == 'overall'")[["session_id", "region", "center_minus_pre_pp", "center_minus_post_pp"]]
    (directory / "summary.md").write_text(f"# Epoch-trained {target} decoding\n\nrun_epoch_batch.py called "
            "run_epoch_session.py on the reviewed roster. Paired near-choice differences in percentage points.\n\n"
            + summary.to_string(index=False) + "\n")
    saved = results.complete_run(directory, kind="epoch_cohort", identity=identity, session_ids=ids,
                                 archives={"epoch_decoding": "epoch_decoding.npz"})
    return dict(report, status="computed", manifest=str(saved))


def main() -> None:
    """Parse reviewed roster and output Paths, then print ordered session reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--target", choices=("choice", "context"), default="choice")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_epoch_batch(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
