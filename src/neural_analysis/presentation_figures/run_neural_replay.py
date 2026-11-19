"""Build Figure 4 neural companions for an exact reviewed session or cohort manifest."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from threadpoolctl import threadpool_limits

from . import preparation, results
from .neural_replay import reconstruct
from .neural_heatmap import attach_units
from .replays import MOTIFS
from .export_figures import export_figures, read_manifest


def run_session(manifest: Path, *, sizes: tuple[int, ...] = (5, 10), motif: str = "ideal_transition",
                rerun: bool = False) -> Path:
    """Publish or reuse a session-local neural replay manifest for the requested ranked group sizes."""
    start = perf_counter()
    source = read_manifest(manifest)
    if source["kind"] not in ("session", "neural_session"):
        raise ValueError("Expected a reviewed presentation session")
    sizes = tuple(dict.fromkeys(sizes))
    if not sizes or any(type(k) is not int or k < 1 for k in sizes):
        raise ValueError("Specify positive integer group sizes")
    archive = manifest.parent / source["archives"]["replays"]
    saved, header = results.load_result(archive)
    metadata = Path(header["sources"][0]["path"])
    inspection = preparation.preflight(metadata, probe_roles=header["probe_roles"])
    if (inspection.meta["sources"] != header["sources"] or inspection.unit_ids != header["unit_ids"]
            or source["session_ids"] != [inspection.session_id] or header["identity"] != source["identity"]):
        raise ValueError("Reviewed session inputs or ordered units have changed")
    upgrading = source["kind"] == "neural_session"
    if upgrading:
        motif = saved["episodes"].motif.iloc[0]
        sizes = tuple(sorted(map(int, saved["activity"].group_size.unique())))
    config = dict(parent=str(manifest.resolve()), parent_identity=source["identity"], sizes=sizes, motif=motif,
                  width_ms=100, version="neural-replay-v2", archive_mtime_ns=archive.stat().st_mtime_ns)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in ("run_neural_replay.py", "neural_replay.py", "replays.py", "decoding.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    identity = digest.hexdigest()
    root = inspection.session.session_root / "analysis_runs"
    cached = results.discover_runs(root, identity, prefix="neural_replay")
    if cached and not rerun:
        return cached[0]
    directory = root / ("neural_replay_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir()
    shutil.copy(__file__, directory)
    with (directory / "run.log").open("w", buffering=1) as log:
        log.write(json.dumps(config) + "\n")
        try:
            prepared = preparation.prepare_choices(metadata, probe_roles=header["probe_roles"],
                                                    window_keys=((preparation.REGIONAL_WINDOW_S, 100),))
            with threadpool_limits(limits=1):
                base = saved if upgrading else reconstruct(prepared, saved, motif, sizes)
                fields = attach_units(prepared, base)
            meta = dict(header, identity=identity, producer="neural_replay.reconstruct", parameters=config,
                        units=dict(header["units"], mean_z="training SD", unit_z="training SD"), seed=None)
            meta["axes"] = dict(header["axes"], unit_z=["selection row", "heatmap_rows", "100 ms bin"])
            results.save_result(directory / "replays.npz", fields, meta)
            summary = (f"# Neural replay for {prepared.session_id}\n\n"
                       f"run_neural_replay.py prepared {motif} from the reviewed replay. "
                       f"Verified individual 100 ms unit rows against saved mean activity for sizes {sizes}.\n")
            (directory / "summary.md").write_text(summary)
            log.write(f"Finished in {perf_counter()-start:.2f} s\n")
            return results.complete_run(directory, kind="neural_session", identity=identity,
                                        session_ids=[prepared.session_id], archives={"replays": "replays.npz"})
        except Exception as error:
            log.write(str(error) + "\n")
            raise


def main() -> None:
    """Accept a reviewed session or cohort manifest and export session-local PNG and HTML companions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--motif", choices=MOTIFS, default="ideal_transition")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    data = read_manifest(args.manifest)
    run = partial(run_session, sizes=tuple(args.group_sizes), motif=args.motif, rerun=args.rerun)
    if data["kind"] == "cohort":
        fields, _ = results.load_result(args.manifest.parent / data["archives"]["cohort"], keys=("roster",))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            manifests = list(pool.map(run, map(Path, fields["roster"].manifest)))
    else:
        manifests = [run(args.manifest)]
    for manifest in manifests:
        print(manifest)
        export_figures(manifest, manifest.parent / "figures")


if __name__ == "__main__":
    main()
