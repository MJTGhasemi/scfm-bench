"""The summary table: one row per (run, scope), written to `results/summary.parquet`.

Scopes of a run:
  test         every test cell; classes with test support. The headline row.
  group        the test cells of one group (D1: one technology); classes with enough
               test cells in that group.
  test_group   the test cells of one named test group of a split that has several
               (Stage 9: `donor`, `tech`, `both`); classes with test support in that
               group. The headline row of such a split, one per group.
  ood_classes  IID runs only: every test cell, averaged over the classes scored in the
               same dataset's OOD test set. The IID side of the robustness gap. When the
               OOD run of the same dataset, model, regime and seed exists (full data),
               the row also holds the gap (IID minus OOD macro-F1), its bootstrap interval
               from independent resamples of the two test sets, and that run's id.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_bench.runner import is_complete

logger = logging.getLogger(__name__)

SCOPE_TEST = "test"
SCOPE_GROUP = "group"
SCOPE_TEST_GROUP = "test_group"
SCOPE_OOD_CLASSES = "ood_classes"

KEY_COLUMNS = ("run_id", "scope", "group")
SUMMARY_COLUMNS = (
    "run_id",
    "dataset",
    "split",
    "model",
    "regime",
    "k",
    "seed",
    "n_train",
    "n_unlabelled",
    "scope",
    "group",
    "n_cells",
    "n_classes",
    "macro_f1",
    "macro_f1_ci_low",
    "macro_f1_ci_high",
    "accuracy",
    "balanced_accuracy",
    "ece",
    "classes",
    "class_f1",
    "class_support",
    "gap",
    "gap_ci_low",
    "gap_ci_high",
    "gap_ood_run_id",
    "fit_s",
    "predict_s",
    "total_s",
    "concurrent_jobs",
    "note",
    "git_sha",
    "git_dirty",
    "config_sha256",
    "predictions_sha256",
)


def discover_runs(runs_dir: Path) -> list[Path]:
    """Complete run directories under `runs_dir`, sorted by name.

    Incomplete directories are skipped with a warning.

    Raises:
        ValueError: if `runs_dir` does not exist.
    """
    if not runs_dir.is_dir():
        raise ValueError(f"runs directory not found: {runs_dir}")
    found = []
    for path in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if is_complete(path):
            found.append(path)
        else:
            logger.warning("skip %s: not a complete run", path)
    return found


def to_frame(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Assemble summary rows into the summary table, sorted by run, scope and group.

    Raises:
        ValueError: if there are no rows, a row has the wrong columns, a (run, scope,
            group) key repeats, or a score is missing or outside [0, 1].
    """
    if not rows:
        raise ValueError("no summary rows: there is no run to score")
    for row in rows:
        if set(row) != set(SUMMARY_COLUMNS):
            raise ValueError(
                f"summary row has columns {sorted(row)}, expected {sorted(SUMMARY_COLUMNS)}"
            )
    frame = pd.DataFrame(list(rows), columns=list(SUMMARY_COLUMNS))
    frame = frame.astype(
        {
            "k": "Int64",
            "seed": "int64",
            "n_train": "int64",
            "n_unlabelled": "int64",
            "n_cells": "int64",
            "n_classes": "int64",
            "gap": "float64",
            "gap_ci_low": "float64",
            "gap_ci_high": "float64",
        }
    )
    frame = frame.sort_values(list(KEY_COLUMNS), na_position="first").reset_index(drop=True)
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("summary rows repeat a (run_id, scope, group) key")
    scores = frame[
        ["macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "accuracy", "balanced_accuracy", "ece"]
    ]
    if scores.isna().any().any() or (scores < 0).any().any() or (scores > 1).any().any():
        raise ValueError("summary scores must be present and within [0, 1]")
    return frame


def write_summary(frame: pd.DataFrame, path: Path) -> None:
    """Write the summary table, replacing any previous one in a single rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=f".tmp-{path.name}-", dir=path.parent)
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        frame.to_parquet(tmp, index=False)
        tmp.chmod(0o644)  # mkstemp creates it owner-only
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_summary(path: Path) -> pd.DataFrame:
    """Read the summary table.

    Raises:
        ValueError: if the file is missing (run `make score`) or lacks expected columns.
    """
    if not path.is_file():
        raise ValueError(f"summary not found: {path}; run `make score`")
    frame = pd.read_parquet(path)
    missing = sorted(set(SUMMARY_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return frame
