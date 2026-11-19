"""Compute or reuse pooled epoch-trained choice decoding for one session."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import resource
import shutil
from time import perf_counter

from threadpoolctl import threadpool_limits

from . import epoch_decoding as epoch, preparation, results
from src.neural_analysis.population_decoding.modeling import LOGISTIC_PARAMETERS


def run_directory(root: Path) -> Path:
    """Create and return a unique epoch run directory below a session or cohort root."""
    directory = root / ("epoch_decoding_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(parents=True)
    for name in ("run_epoch_session.py", "run_epoch_batch.py"):
        shutil.copyfile(Path(__file__).with_name(name), directory / name)
    return directory


def reference_archive(manifest: Path | None, session_id: str) -> Path | None:
    """Resolve the named completed presentation session manifest to its regional NPZ or None."""
    if manifest is None or not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    if (data.get("kind") != "session" or data.get("session_ids") != [session_id]
            or data.get("analysis_version") != results.ANALYSIS_VERSION):
        return None
    path = manifest.parent / data["archives"]["regional"]
    return path if path.is_file() else None


def run_epoch_session(metadata_path: Path, reference_manifest: Path | None = None, *,
                      target: str = "choice", rerun: bool = False, dry_run: bool = False) -> dict:
    """Run or inspect one live metadata Path. Return status, manifest Path string and timing in seconds."""
    started = perf_counter()
    inspected = preparation.preflight(metadata_path)
    root = inspected.session.session_root / "analysis_runs"
    manifest = Path(reference_manifest).resolve() if reference_manifest else None
    archive = reference_archive(manifest, inspected.session_id)
    scientific = hashlib.sha256()
    package = Path(__file__).parent
    for path in [package / name for name in ("epoch_decoding.py", "preparation.py", "decoding.py", "run_epoch_session.py")] + [
            package.parent / "population_decoding" / name for name in ("modeling.py", "features.py", "targets.py")]:
        scientific.update(path.read_bytes())
    reference_id = [str(manifest), archive.stat().st_mtime_ns, archive.stat().st_size] if archive else None
    configuration = dict(target=target, version=epoch.VERSION, sources=inspected.meta["sources"], roles=inspected.probe_roles,
                         reference=reference_id, scientific_code=scientific.hexdigest())
    identity = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    report = dict(session_id=inspected.session_id, metadata=str(metadata_path), identity=identity, manifest=None)
    if dry_run:
        return dict(report, status="dry-run")
    matches = results.discover_runs(root, identity, prefix="epoch_decoding")
    if matches and not rerun:
        return dict(report, status="reused", manifest=str(matches[0]))
    directory = run_directory(root)
    with (directory / "run.log").open("w", buffering=1) as log:
        log.write(json.dumps(configuration) + "\n")
        try:
            prepared = preparation.prepare_choices(metadata_path, window_keys=(epoch.KEY,))
            if prepared.meta["sources"] != inspected.meta["sources"]:
                raise ValueError("Session sources changed during preparation")
            if set(prepared.windows[epoch.KEY].counts) != set(preparation.REGIONS):
                raise ValueError(f"Missing jointly covered regional counts. {prepared.unavailable}")
            reference = None
            if archive:
                fields, header = results.load_result(archive, keys=("probabilities", "folds", "classes"))
                reference = epoch.compatible_reference(prepared, fields, header, target)
                del fields
            origin = str(archive) if reference is not None else "computed on full window"
            with threadpool_limits(limits=1):
                fields = epoch.compute_epoch_decoding(prepared, reference, target=target)
            header = dict(configuration, producer="epoch_decoding.compute_epoch_decoding", identity=identity,
                          session_id=prepared.session_id, unit_ids=prepared.unit_ids, reference_origin=origin,
                          seed=None, parameters=dict(epochs_bins=epoch.EPOCHS, width_ms=100, model=dict(LOGISTIC_PARAMETERS),
                                                   scaling="variable units standardized on training choices and epoch"),
                          axes=dict(probabilities=["region", "epoch", "choice", "bin", "class"],
                                    group_masks=["group", "choice"]), units=dict(bin_edges_s="choice-relative seconds",
                                    balanced_accuracy="fraction", contrasts="percentage points", rates="Hz"))
            results.save_result(directory / "epoch_decoding.npz", fields, header)
            elapsed = perf_counter() - started
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            summary = [f"# Epoch-trained {target} decoding | {prepared.session_id}", "",
                       "run_epoch_session.py (batch entry run_epoch_batch.py) compares equally long training epochs.",
                       f"Evaluated {len(fields['trial_ids'])} choices. Full-window reference from {origin}.", ""]
            for row in fields["contrasts"].query("group == 'overall'").itertuples():
                summary.append(f"- {row.region} near choice: centered minus pre {row.center_minus_pre_pp:+.1f} pp, "
                               f"centered minus post {row.center_minus_post_pp:+.1f} pp.")
            (directory / "summary.md").write_text("\n".join(summary) + "\n")
            log.write(f"{len(fields['trial_ids'])} eligible choices; reference {origin}; "
                      f"elapsed {elapsed:.2f} s; peak RSS {peak} KiB\n")
            log.write(fields["folds"].to_string(index=False) + "\n")
            saved = results.complete_run(directory, kind="epoch_session", identity=identity,
                                         session_ids=[prepared.session_id], archives={"epoch_decoding": "epoch_decoding.npz"})
        except Exception as error:
            log.write(f"{type(error).__name__}: {error}\n")
            raise
    return dict(report, status="computed", elapsed_s=elapsed, peak_rss_kib=peak, reference_origin=origin, manifest=str(saved))


def main() -> None:
    """Parse session metadata and optional reviewed manifest paths and print the run report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-metadata", required=True, type=Path)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--target", choices=("choice", "context"), default="choice")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_epoch_session(args.session_metadata, args.reference_manifest, target=args.target, dry_run=args.dry_run,
                                       rerun=args.rerun), indent=2))


if __name__ == "__main__":
    main()
