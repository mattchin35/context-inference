"""Prepare or retrieve verified context-switch choice CSVs for one session."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import project_utils, switch_persistence


PRODUCER_VERSION = "context_switch_choices_v2"
OUTPUT_SUFFIXES = {
    "persistence_summary": "_switch_persistence_summary.csv",
    "persistence_detail": "_switch_persistence_trials.csv",
    "accuracy_summary": "_post_first_correct_accuracy_summary.csv",
    "accuracy_detail": "_post_first_correct_accuracy_trials.csv",
}


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of one file path."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_owned_csv(path: Path, session: str, suffix: str) -> pd.DataFrame:
    """Read a block- or trial-row CSV for a full session ID.

    Columns and units are unchanged. The returned DataFrame retains literal
    missing-value markers. Older block exports may have a date-only session_ID
    tag alongside an authoritative full session ID. Without a session column,
    the file's basename must carry the full ID and standard suffix.
    """
    table = pd.read_csv(path, na_filter=False)
    full_fields = ("session", "source_session_id", "session_id")
    session_fields = [field for field in full_fields if field in table.columns]
    mouse_fields = [field for field in ("mouse", "source_mouse") if field in table.columns]
    mouse = session.rsplit("_", 2)[0]
    has_legacy_tag = "session_ID" in table.columns
    allowed_tags = (session,)
    if suffix == "_block_performance.csv" and session_fields:
        allowed_tags += (session.rsplit("_", 1)[0],)
    if (
        (not session_fields and not has_legacy_tag and path.name != session + suffix)
        or any(not table[field].eq(session).all() for field in session_fields)
        or (has_legacy_tag and not table["session_ID"].isin(allowed_tags).all())
        or any(not table[field].eq(mouse).all() for field in mouse_fields)
    ):
        raise ValueError(f"Session ownership differs from {session}: {path}")
    return table


def verify_cached_outputs(
    directory: Path, source_key: dict[str, str], paths: dict[str, Path]
) -> dict[str, str] | None:
    """Verify a session cache directory against source and output SHA-256.

    The source key maps identity fields to strings. Output paths are absolute
    and keyed by kind. Return their kind-to-digest map or None for a cache miss.
    """
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("source") != source_key:
            return None
        digests = {kind: file_sha256(path) for kind, path in paths.items()}
    except (OSError, ValueError):
        return None
    return digests if manifest.get("outputs") == digests else None


def prepare_choice_files(
    session: str, block_csv: Path, augmented_trial_csv: Path, output_root: Path
) -> list[tuple[str, Path, str]]:
    """Prepare the two existing behavioral outcomes for one full session ID.

    The input paths point to the owning block (one row/block) and augmented
    trial (one row/attempt) CSVs. IDs and choice counts are dimensionless.
    The output root is writable. Return four (kind, absolute path, SHA-256)
    tuples for the original summary and trial-detail file formats.
    """
    if re.fullmatch(r"[A-Za-z0-9_-]+_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}", session) is None:
        raise ValueError("Expected one full session ID.")
    block_suffix = "_block_performance.csv"
    trial_suffix = "_augmented_trials.csv"
    source_key = {
        "session": session,
        "version": PRODUCER_VERSION,
        "block_sha256": file_sha256(block_csv),
        "augmented_sha256": file_sha256(augmented_trial_csv),
        "producer_sha256": file_sha256(Path(switch_persistence.__file__)),
        "parsing_sha256": file_sha256(Path(project_utils.__file__)),
    }
    # A renamed input must prove its ownership independently of a cache hit.
    blocks = None if block_csv.name == session + block_suffix else read_owned_csv(block_csv, session, block_suffix)
    trials = None if augmented_trial_csv.name == session + trial_suffix else read_owned_csv(
        augmented_trial_csv, session, trial_suffix
    )
    identity = hashlib.sha256(json.dumps(source_key, sort_keys=True).encode("ascii")).hexdigest()
    directory = output_root.resolve() / session / PRODUCER_VERSION / identity
    paths = {kind: directory / (session + suffix) for kind, suffix in OUTPUT_SUFFIXES.items()}
    digests = verify_cached_outputs(directory, source_key, paths)
    if digests is None:
        if blocks is None:
            blocks = read_owned_csv(block_csv, session, block_suffix)
        if trials is None:
            trials = read_owned_csv(augmented_trial_csv, session, trial_suffix)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare_choices_", dir=directory.parent) as temporary:
            staging = Path(temporary)
            switch_persistence.save_switch_persistence_outputs(blocks, trials, staging, session)
            switch_persistence.save_post_first_correct_accuracy_outputs(blocks, trials, staging, session)
            if (
                file_sha256(block_csv) != source_key["block_sha256"]
                or file_sha256(augmented_trial_csv) != source_key["augmented_sha256"]
            ):
                raise ValueError(f"Choice inputs changed during preparation for {session}.")
            digests = {kind: file_sha256(staging / path.name) for kind, path in paths.items()}
            marker = staging / "manifest.json"
            marker.write_text(json.dumps({"source": source_key, "outputs": digests}, sort_keys=True))
            directory.mkdir(exist_ok=True)
            for path in paths.values():
                (staging / path.name).replace(path)
            marker.replace(directory / marker.name)
    return [(kind, path, digests[kind]) for kind, path in paths.items()]


def main() -> None:
    """Read command-line strings and write a four-row TSV path/hash manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--block-csv", type=Path, required=True)
    parser.add_argument("--augmented-trial-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    try:
        rows = prepare_choice_files(options.session, options.block_csv, options.augmented_trial_csv, options.output_root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("kind", "path", "sha256"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
