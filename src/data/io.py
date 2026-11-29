"""Data I/O: the only place that builds data paths.

Layout under the data root ($AQF_DATA_DIR, default <repo>/data):
    raw/<source>/<dataset>/data.parquet + _manifest.json
    processed/<dataset>/data.parquet + _manifest.json
    reference/<dataset>/data.parquet + _manifest.json
Large datasets (over ~1M rows) hold part-<key>.parquet files (e.g. one per year) instead of data.parquet.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYERS = ("raw", "processed", "reference")
DATA_FILE = "data.parquet"
MANIFEST_FILE = "_manifest.json"

DIAGNOSTIC_COLUMNS = (
    "iteration",
    "mean_reward",
    "loss",
    "approximate_kl",
    "clip_fraction",
    "n_transitions",
    "n_updates",
    "iteration_seconds",
    "elapsed_seconds",
)


class TrainingDiagnostics:
    """Durable per-iteration CSV; discard uncheckpointed rows when resuming."""

    def __init__(self, run_id: str, completed: int, resume: bool) -> None:
        self.path = run_path(run_id) / "training" / "diagnostics.csv"
        self.elapsed_seconds = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        if self.path.exists():
            if not resume:
                raise FileExistsError(f"Diagnostics already exist: {self.path}")
            with self.path.open(newline="") as source:
                lines = source.readlines()
                if lines and not lines[-1].endswith("\n"):
                    lines.pop()  # drop torn last row from an interrupted append
                reader = csv.DictReader(lines)
                if reader.fieldnames != list(DIAGNOSTIC_COLUMNS):
                    raise ValueError("Unexpected training diagnostics columns")
                for row in reader:
                    # hard kill can leave a half row and rows get flushed before checkpoints
                    # so only the tail after the checkpoint is safe to drop
                    try:
                        iteration = int(row["iteration"])
                    except (ValueError, TypeError):
                        raise ValueError("Invalid diagnostics iteration") from None
                    if iteration > completed:
                        break
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError("Incomplete checkpointed diagnostics row")
                    if rows and iteration <= int(rows[-1]["iteration"]):
                        raise ValueError("Diagnostics iterations must increase")
                    rows.append(row)
            if rows:
                self.elapsed_seconds = float(rows[-1]["elapsed_seconds"])
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", dir=self.path.parent, suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=DIAGNOSTIC_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        self.stream = self.path.open("a", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=DIAGNOSTIC_COLUMNS)
        return self

    def append(self, metrics: dict) -> None:
        """Flush and sync metrics before the corresponding checkpoint is saved."""
        self.writer.writerow(metrics)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def __exit__(self, *args) -> None:
        self.stream.close()


def run_path(run_id: str) -> Path:
    """Local licensed run directory under processed/rl_runs; run_id is a plain name."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Run ID must contain only letters, digits, underscores or hyphens")
    return dataset_path(f"rl_runs/{run_id}", "processed")


def write_training_checkpoint(run_id: str, arrays: dict[str, np.ndarray], metadata: dict) -> Path:
    """Atomically replace the latest numeric training archive; retain it on failed writes."""
    directory = run_path(run_id) / "training"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "latest.npz"
    encoded = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, metadata=encoded, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def read_training_checkpoint(run_id: str) -> tuple[dict[str, np.ndarray], dict]:
    """Read a numeric archive without allowing executable pickle objects."""
    with np.load(run_path(run_id) / "training" / "latest.npz", allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
        return {key: archive[key].copy() for key in archive.files if key != "metadata"}, metadata


def write_checkpoint(
    run_id: str,
    model_state: dict[str, np.ndarray],
    metadata: dict,
    optimizer_state: dict[str, np.ndarray] | None = None,
) -> Path:
    """Framework-neutral checkpoint: named numeric arrays plus JSON metadata.

    Student code exports/imports model and optimizer tensors as NumPy arrays.
    No pickled executable objects; nested optimizer structure belongs in metadata.
    Existing checkpoints are not overwritten.
    """
    directory = run_path(run_id) / "checkpoint"
    if directory.exists():
        raise FileExistsError(f"Checkpoint already exists: {directory}")
    states = {"model": model_state, "optimizer": optimizer_state or {}}
    for values in states.values():
        if any(
            not isinstance(k, str) or not isinstance(v, np.ndarray) or v.dtype.kind not in "biufc"
            for k, v in values.items()
        ):
            raise ValueError("Checkpoint states must map names to numeric NumPy arrays")
    encoded = json.dumps({"metadata": metadata, "keys": {k: list(v) for k, v in states.items()}}, indent=2)
    directory.mkdir(parents=True)
    for name, values in states.items():
        np.savez_compressed(directory / f"{name}.npz", *values.values())
    (directory / MANIFEST_FILE).write_text(encoded + "\n")
    return directory


def read_checkpoint(run_id: str, expected: dict | None = None) -> tuple[dict, dict, dict]:
    """Load array states/metadata for student model reconstruction; never unpickle."""
    directory = run_path(run_id) / "checkpoint"
    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    for key, value in (expected or {}).items():
        if manifest["metadata"].get(key) != value:
            raise ValueError(f"Checkpoint metadata mismatch: {key}")
    states = []
    for name in ("model", "optimizer"):
        with np.load(directory / f"{name}.npz", allow_pickle=False) as archive:
            states.append({key: archive[f"arr_{i}"].copy() for i, key in enumerate(manifest["keys"][name])})
    return states[0], states[1], manifest["metadata"]


def _dotenv_value(key: str) -> str | None:
    """Value of `key` in <repo>/.env (simple KEY=VALUE lines), if present."""
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            return value.strip().strip("'\"")
    return None


def data_root() -> Path:
    """Data root: $AQF_DATA_DIR, else AQF_DATA_DIR in .env, else <repo>/data."""
    root = os.environ.get("AQF_DATA_DIR") or _dotenv_value("AQF_DATA_DIR")
    return Path(root).expanduser() if root else REPO_ROOT / "data"


def dataset_path(name: str, layer: str, source: str | None = None) -> Path:
    """Directory of a dataset. Raw datasets also need their `source` (e.g. 'wrds_comp')."""
    if layer not in LAYERS:
        raise ValueError(f"Unknown layer {layer!r}; expected one of {LAYERS}")
    if layer == "raw":
        if not source:
            raise ValueError("Raw datasets need a source, e.g. source='wrds_crsp'")
        return data_root() / "raw" / source / name
    return data_root() / layer / name


def read_manifest(name: str, layer: str = "processed", source: str | None = None) -> dict | None:
    """The dataset's manifest, or None if the dataset does not exist yet."""
    path = dataset_path(name, layer, source) / MANIFEST_FILE
    return json.loads(path.read_text()) if path.exists() else None


def dataset_parts(name: str, layer: str = "processed", source: str | None = None) -> list[str]:
    """Keys of a dataset's part files (e.g. ['1990', '1991', ...]); empty for a single-file dataset."""
    directory = dataset_path(name, layer, source)
    return sorted(path.stem.removeprefix("part-") for path in directory.glob("part-*.parquet"))


def read_dataset(
    name: str,
    layer: str = "processed",
    source: str | None = None,
    parts: Iterable[str] | None = None,
    columns: list[str] | None = None,
    filters: list[tuple] | None = None,
) -> pd.DataFrame:
    """Load a dataset written by write_dataset or write_parts.

    `parts` selects part keys (default: all). `columns` and `filters` are passed to pd.read_parquet,
    e.g. filters=[("permno", "==", 14593)] reads only those rows.
    """
    directory = dataset_path(name, layer, source)
    if (directory / DATA_FILE).exists():
        return pd.read_parquet(directory / DATA_FILE, columns=columns, filters=filters)
    keys = dataset_parts(name, layer, source) if parts is None else [str(key) for key in parts]
    frames = [
        pd.read_parquet(directory / f"part-{key}.parquet", columns=columns, filters=filters) for key in keys
    ]
    if not frames:
        raise FileNotFoundError(f"No data in {directory}")
    return pd.concat(frames, ignore_index=True)


def code_version() -> str:
    """Current git commit hash, with '-dirty' if the working tree has changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def _write_manifest(directory: Path, name: str, layer: str, manifest: dict, source: str | None, stats: dict):
    timestamp_key = "pulled_at" if layer == "raw" else "built_at"
    full_manifest = {
        "dataset": name,
        "layer": layer,
        "source": source or manifest.get("source", "derived"),
        **manifest,
        timestamp_key: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": code_version(),
        **stats,
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(full_manifest, indent=2) + "\n")


def _date_range(df: pd.DataFrame) -> list[str] | None:
    if "date" not in df.columns or not len(df):
        return None
    return [str(df["date"].min().date()), str(df["date"].max().date())]


def _clear(directory: Path) -> None:
    """Remove a dataset's data and manifest files, so no stale file survives a rewrite."""
    for path in [directory / DATA_FILE, directory / MANIFEST_FILE, *directory.glob("part-*.parquet")]:
        path.unlink(missing_ok=True)


def write_dataset(df: pd.DataFrame, name: str, layer: str, manifest: dict, source: str | None = None) -> Path:
    """Write data.parquet (zstd) and _manifest.json; return the dataset directory.

    `manifest` holds the caller's fields (source, query or inputs, units, notes,
    pulled_by). Dataset name, layer, timestamp, code version, date range, row
    count and column dtypes are filled in here.
    """
    directory = dataset_path(name, layer, source)
    directory.mkdir(parents=True, exist_ok=True)
    _clear(directory)
    df.to_parquet(directory / DATA_FILE, index=False, compression="zstd")
    stats = {
        "date_range": _date_range(df),
        "n_rows": len(df),
        "columns": {column: str(dtype) for column, dtype in df.dtypes.items()},
    }
    _write_manifest(directory, name, layer, manifest, source, stats)
    return directory


def write_parts(
    parts: Iterable[tuple[str, pd.DataFrame]],
    name: str,
    layer: str,
    manifest: dict,
    source: str | None = None,
) -> Path:
    """Write a large dataset as part-<key>.parquet files plus one _manifest.json; return the directory.

    `parts` yields (key, frame) pairs, e.g. one per year, so the whole dataset never has to be in
    memory. Empty frames are skipped. The manifest is written last: an interrupted write leaves
    no manifest, so the dataset counts as missing and is rebuilt.
    """
    directory = dataset_path(name, layer, source)
    directory.mkdir(parents=True, exist_ok=True)
    _clear(directory)
    n_rows, dates, columns = 0, [], None
    for key, df in parts:
        if df.empty:
            continue
        df.to_parquet(directory / f"part-{key}.parquet", index=False, compression="zstd")
        n_rows += len(df)
        dates += _date_range(df) or []
        columns = columns or {column: str(dtype) for column, dtype in df.dtypes.items()}
    stats = {
        "date_range": [min(dates), max(dates)] if dates else None,
        "n_rows": n_rows,
        "parts": dataset_parts(name, layer, source),
        "columns": columns,
    }
    _write_manifest(directory, name, layer, manifest, source, stats)
    return directory
