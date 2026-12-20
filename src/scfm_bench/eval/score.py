"""Score saved predictions. The only code that reads test labels after a run.

Usage: python -m scfm_bench.eval.score --config configs/scoring.yaml

Reads every complete run under the runs directory (`predictions.parquet` and `run.json`)
and rebuilds the summary table. Scoring rules (docs/DECISIONS.md):
  - Macro-F1 is averaged over the classes with test support. A prediction of a class
    absent from test still counts as an error on the true class.
  - Group scores (D1: per technology) average over the classes with enough test cells in
    the group. The group of a test cell is joined from the dataset by barcode.
  - A split with several named test groups (Stage 9) gets one row per test group,
    averaged over the classes with test support in that group. The group of a test cell
    comes from the split's frozen `test_groups.csv`, never from the predictions.
  - IID runs get a second row averaged over the classes scored in the same dataset's OOD
    test set, so the robustness gap compares the same classes. The gap's interval
    resamples the IID and the OOD test cells independently.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from scfm_bench.eval import metrics
from scfm_bench.eval.bootstrap import (
    Difference,
    Statistic,
    bootstrap_ci,
    paired_bootstrap,
    paired_gap_difference,
    unpaired_difference,
)
from scfm_bench.eval.metrics import IntArray
from scfm_bench.eval.spec import GroupScoreSpec, ScoringConfig, load_scoring_config
from scfm_bench.eval.summary import (
    SCOPE_GROUP,
    SCOPE_OOD_CLASSES,
    SCOPE_TEST,
    SCOPE_TEST_GROUP,
    discover_runs,
    to_frame,
    write_summary,
)
from scfm_bench.models.base import FloatArray
from scfm_bench.provenance import RunRecord, file_sha256
from scfm_bench.runner import PREDICTIONS_FILE, PROBA_PREFIX, RUN_RECORD_FILE
from scfm_bench.splits.files import read_test_groups
from scfm_bench.splits.split import SplitError

logger = logging.getLogger(__name__)


class ScoringError(ValueError):
    """Raised when saved predictions cannot be scored as the rules require."""


@dataclass(frozen=True)
class RunPredictions:
    """One run's saved predictions, with labels encoded as codes into `labels`."""

    record: RunRecord
    barcodes: tuple[str, ...]
    labels: tuple[str, ...]
    y_true: IntArray
    y_pred: IntArray
    confidence: FloatArray

    def supported(self, cells: IntArray, min_cells: int = 1) -> tuple[str, ...]:
        """Classes with at least `min_cells` true cells among `cells` (positions)."""
        counts = np.bincount(self.y_true[cells], minlength=len(self.labels))
        return tuple(label for label, n in zip(self.labels, counts, strict=True) if n >= min_cells)


@dataclass(frozen=True)
class Scope:
    """What one summary row is computed on: which test cells, averaged over which classes."""

    kind: str
    group: str | None
    cells: IntArray
    classes: tuple[str, ...]


def read_record(run_dir: Path) -> RunRecord:
    return RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())


def load_run(run_dir: Path) -> RunPredictions:
    """Read and verify a run's predictions.

    Raises:
        ScoringError: if the predictions file does not match the hash or the cell count in
            `run.json`, repeats a barcode, has null labels, or has no probability columns.
    """
    record = read_record(run_dir)
    path = run_dir / PREDICTIONS_FILE
    found = file_sha256(path)
    if found != record.predictions_sha256:
        raise ScoringError(
            f"{path} has sha256 {found}, but run.json records {record.predictions_sha256}; "
            "the predictions were changed after the run"
        )
    table = pd.read_parquet(path)
    proba_cols = [c for c in table.columns if c.startswith(PROBA_PREFIX)]
    if not proba_cols:
        raise ScoringError(f"{path} has no {PROBA_PREFIX}<class> columns")
    if len(table) != record.n_test:
        raise ScoringError(f"{path} has {len(table)} rows, but run.json records {record.n_test}")
    if not table["barcode"].is_unique:
        raise ScoringError(f"{path} repeats a barcode")
    if table[["y_true", "y_pred"]].isna().any().any():
        raise ScoringError(f"{path} has null labels")
    labels, y_true, y_pred = metrics.encode_labels(
        table["y_true"].astype(str).tolist(), table["y_pred"].astype(str).tolist()
    )
    return RunPredictions(
        record=record,
        barcodes=tuple(table["barcode"].astype(str)),
        labels=tuple(labels),
        y_true=y_true,
        y_pred=y_pred,
        confidence=table[proba_cols].to_numpy(dtype=np.float64).max(axis=1),
    )


def load_groups(run: RunPredictions, column: str) -> list[str]:
    """The value of obs column `column` for each test cell, joined from the dataset by barcode.

    Reads only `obs` of the dataset file named in the run's config.

    Raises:
        ScoringError: if the dataset file or the column is missing, or a barcode is unknown.
    """
    path = run.record.config.get("dataset", {}).get("path")
    if path is None or not Path(path).is_file():
        raise ScoringError(
            f"run {run.record.run_id}: dataset file {path!r} not found; group scores by "
            f"{column!r} need it (run `make data`)"
        )
    backed = ad.read_h5ad(path, backed="r")
    try:
        obs = backed.obs.copy()
    finally:
        backed.file.close()
    if column not in obs.columns:
        raise ScoringError(f"{path}: obs has no column {column!r}; found {list(obs.columns)}")
    unknown = sorted(set(run.barcodes) - set(obs.index))
    if unknown:
        raise ScoringError(
            f"run {run.record.run_id}: {len(unknown)} test barcodes are not in {path}, "
            f"for example {unknown[:3]}"
        )
    return [str(value) for value in obs.loc[list(run.barcodes), column]]


def load_test_groups(run: RunPredictions) -> dict[str, IntArray]:
    """The named test groups of the run's split, as positions into the run's test cells.

    Read from `test_groups.csv` in the split directory named in the run's config, which
    is verified against the hash in `splits.json`. Groups are in name order.

    Raises:
        ScoringError: if the run's config names no split directory, the directory has no
            valid test groups, or the groups do not hold exactly the run's test cells,
            each once.
    """
    run_id = run.record.run_id
    splits_dir = run.record.config.get("dataset", {}).get("splits_dir")
    if splits_dir is None:
        raise ScoringError(
            f"run {run_id}: its config names no split directory, so its test groups cannot be read"
        )
    try:
        groups = read_test_groups(Path(splits_dir))
    except SplitError as exc:
        raise ScoringError(f"run {run_id}: {exc}") from exc
    position = {barcode: i for i, barcode in enumerate(run.barcodes)}
    grouped = [barcode for barcodes in groups.values() for barcode in barcodes]
    if len(grouped) != len(set(grouped)):
        raise ScoringError(f"run {run_id}: {splits_dir} puts a test cell in two test groups")
    if set(grouped) != set(position):
        missing = sorted(set(position) - set(grouped))
        extra = sorted(set(grouped) - set(position))
        raise ScoringError(
            f"run {run_id}: the test groups of {splits_dir} do not hold exactly the run's "
            f"test cells: {len(missing)} predicted cells are in no group (for example "
            f"{missing[:3]}) and {len(extra)} grouped cells were not predicted (for "
            f"example {extra[:3]})"
        )
    return {
        name: np.array(sorted(position[b] for b in barcodes), dtype=np.int64)
        for name, barcodes in groups.items()
    }


def _codes(run: RunPredictions, classes: Sequence[str]) -> IntArray:
    code = {label: i for i, label in enumerate(run.labels)}
    return np.array([code[c] for c in classes], dtype=np.int64)


def scopes_for(
    run: RunPredictions,
    group_spec: GroupScoreSpec | None,
    ood_classes: tuple[str, ...] | None,
    test_groups: bool = False,
) -> list[Scope]:
    """The summary rows a run gets (see `eval/summary.py` for the scope kinds).

    Args:
        group_spec: the group scoring rule for this run's dataset and split, if any.
        ood_classes: the classes scored in this dataset's OOD test set, if an OOD run exists.
        test_groups: the run's split has several named test groups; each gets a row.

    Raises:
        ScoringError: if an OOD run's scored classes differ from `ood_classes`, an IID
            test set lacks one of them, or the test groups cannot be read (see
            `load_test_groups`).
    """
    record = run.record
    everything = np.arange(len(run.barcodes), dtype=np.int64)
    test_classes = run.supported(everything)
    scopes = [Scope(SCOPE_TEST, None, everything, test_classes)]

    if record.split == "ood" and ood_classes is not None and test_classes != ood_classes:
        raise ScoringError(
            f"run {record.run_id}: classes with test support are {list(test_classes)}, but "
            f"another OOD run of {record.dataset} has {list(ood_classes)}"
        )
    if record.split == "iid" and ood_classes is not None:
        missing = sorted(set(ood_classes) - set(test_classes))
        if missing:
            raise ScoringError(
                f"run {record.run_id}: the IID test set has no cell of {missing}, which the "
                "OOD test set scores; the robustness gap cannot use matching classes"
            )
        scopes.append(Scope(SCOPE_OOD_CLASSES, None, everything, ood_classes))

    if test_groups:
        for name, cells in load_test_groups(run).items():
            scopes.append(Scope(SCOPE_TEST_GROUP, name, cells, run.supported(cells)))

    if group_spec is not None:
        groups = np.array(load_groups(run, group_spec.column), dtype=str)
        for value in sorted(set(groups)):
            cells = np.flatnonzero(groups == value).astype(np.int64)
            classes = run.supported(cells, group_spec.min_test_cells_per_class)
            if not classes:
                logger.warning(
                    "run %s: no class has %d test cells in %s=%s; group not scored",
                    record.run_id,
                    group_spec.min_test_cells_per_class,
                    group_spec.column,
                    value,
                )
                continue
            scopes.append(Scope(SCOPE_GROUP, value, cells, classes))
    return scopes


def few_shot_note(record: RunRecord) -> str | None:
    """The footnote a model's config attaches to its few-shot runs on this dataset, if any."""
    note = record.config.get("model", {}).get("params", {}).get("few_shot_note")
    if record.k is None or not isinstance(note, dict) or note.get("dataset") != record.dataset:
        return None
    return str(note["text"])


def score_scope(run: RunPredictions, scope: Scope, config: ScoringConfig) -> dict[str, Any]:
    """One summary row: metrics on the scope's cells, macro-averaged over its classes."""
    n_labels = len(run.labels)
    true, pred = run.y_true[scope.cells], run.y_pred[scope.cells]
    codes = _codes(run, scope.classes)
    cm = metrics.confusion_matrix(true, pred, n_labels)

    def resampled_macro_f1(idx: IntArray) -> float:
        return metrics.macro_f1(metrics.confusion_matrix(true[idx], pred[idx], n_labels), codes)

    interval = bootstrap_ci(
        resampled_macro_f1,
        len(scope.cells),
        n_resamples=config.bootstrap.n_resamples,
        confidence=config.bootstrap.confidence,
        seed=config.bootstrap.seed,
    )
    record = run.record
    return {
        "run_id": record.run_id,
        "dataset": record.dataset,
        "split": record.split,
        "model": record.model,
        "regime": record.regime,
        "k": record.k,
        "seed": record.seed,
        "n_train": record.n_train,
        "n_unlabelled": record.n_unlabelled,
        "scope": scope.kind,
        "group": scope.group,
        "n_cells": len(scope.cells),
        "n_classes": len(scope.classes),
        "macro_f1": metrics.macro_f1(cm, codes),
        "macro_f1_ci_low": interval.low,
        "macro_f1_ci_high": interval.high,
        "accuracy": metrics.accuracy(cm),
        "balanced_accuracy": metrics.balanced_accuracy(cm, codes),
        "ece": metrics.expected_calibration_error(
            run.confidence[scope.cells], true == pred, config.ece_bins
        ),
        "classes": list(scope.classes),
        "class_f1": metrics.class_f1(cm)[codes].tolist(),
        "class_support": metrics.support(cm)[codes].tolist(),
        "gap": None,
        "gap_ci_low": None,
        "gap_ci_high": None,
        "gap_ood_run_id": None,
        "fit_s": record.timings.fit_s,
        "predict_s": record.timings.predict_s,
        "total_s": record.timings.total_s,
        "concurrent_jobs": record.concurrent_jobs,
        "note": few_shot_note(record),
        "git_sha": record.git_sha,
        "git_dirty": record.git_dirty,
        "config_sha256": record.config_sha256,
        "predictions_sha256": record.predictions_sha256,
    }


def macro_f1_statistic(run: RunPredictions, classes: Sequence[str]) -> Statistic:
    """Macro-F1 of `run` over `classes`, as a function of resampled test-cell positions."""
    codes, n_labels = _codes(run, classes), len(run.labels)

    def statistic(idx: IntArray) -> float:
        cm = metrics.confusion_matrix(run.y_true[idx], run.y_pred[idx], n_labels)
        return metrics.macro_f1(cm, codes)

    return statistic


def gap_interval(
    iid: RunPredictions, ood: RunPredictions, classes: Sequence[str], config: ScoringConfig
) -> Difference:
    """The robustness gap, IID minus OOD macro-F1 over `classes`, with its interval.

    The two test sets hold different cells, so they are resampled independently.
    """
    return unpaired_difference(
        macro_f1_statistic(iid, classes),
        len(iid.barcodes),
        macro_f1_statistic(ood, classes),
        len(ood.barcodes),
        n_resamples=config.bootstrap.n_resamples,
        confidence=config.bootstrap.confidence,
        seed=config.bootstrap.seed,
    )


def score_run(
    run_dir: Path,
    config: ScoringConfig,
    ood_classes: tuple[str, ...] | None = None,
    ood_pair: Path | None = None,
) -> list[dict[str, Any]]:
    """Score one run directory into its summary rows.

    Args:
        ood_classes: the classes scored in this dataset's OOD test set, if known.
        ood_pair: for an IID run, the OOD run of the same dataset, model, regime and seed;
            the robustness gap is then added to the run's `ood_classes` row.

    Raises:
        ScoringError: see `load_run`, `load_groups`, `load_test_groups` and `scopes_for`.
    """
    run = load_run(run_dir)
    group_spec = config.group_spec(run.record.dataset, run.record.split)
    grouped = run.record.dataset in config.test_group_datasets
    scopes = scopes_for(run, group_spec, ood_classes, test_groups=grouped)
    rows = [score_scope(run, scope, config) for scope in scopes]
    if ood_pair is not None and ood_classes is not None and run.record.split == "iid":
        ood = load_run(ood_pair)
        gap = gap_interval(run, ood, ood_classes, config)
        for row in rows:
            if row["scope"] == SCOPE_OOD_CLASSES:
                row.update(
                    gap=gap.difference,
                    gap_ci_low=gap.low,
                    gap_ci_high=gap.high,
                    gap_ood_run_id=ood.record.run_id,
                )
    return rows


def _pair_key(record: RunRecord) -> tuple[str, str, str, int]:
    return (record.dataset, record.model, record.regime, record.seed)


def ood_scored_classes(run_dirs: Sequence[Path]) -> dict[str, tuple[str, ...]]:
    """Per dataset, the classes with test support in its OOD test set.

    Taken from the true labels saved by the first OOD run of each dataset; `scopes_for`
    checks that every other OOD run of the dataset agrees.
    """
    found: dict[str, tuple[str, ...]] = {}
    for run_dir in run_dirs:
        record = read_record(run_dir)
        if record.split == "ood" and record.dataset not in found:
            y_true = pd.read_parquet(run_dir / PREDICTIONS_FILE, columns=["y_true"])["y_true"]
            found[record.dataset] = tuple(sorted(set(y_true.astype(str))))
    return found


def build_summary(config: ScoringConfig) -> pd.DataFrame:
    """Score every complete run under `config.runs_dir`.

    Raises:
        ScoringError: if `require_clean_runs` is set and a run was not made from a clean
            git tree, or a run cannot be scored.
        ValueError: if the runs directory is missing or holds no complete run.
    """
    run_dirs = discover_runs(config.runs_dir)
    if config.require_clean_runs:
        unclean = [d.name for d in run_dirs if read_record(d).git_dirty is not False]
        if unclean:
            raise ScoringError(
                f"{len(unclean)} runs were not made from a clean git tree and are not scored: "
                f"{unclean}. Rerun them from a commit (deleting results needs approval)."
            )
    ood_classes = ood_scored_classes(run_dirs)
    records = {run_dir: read_record(run_dir) for run_dir in run_dirs}
    full_ood = {
        _pair_key(r): run_dir for run_dir, r in records.items() if r.split == "ood" and r.k is None
    }
    rows: list[dict[str, Any]] = []
    for run_dir, record in records.items():
        if record.dataset not in ood_classes:
            logger.warning(
                "no OOD run of %s: %s gets no ood_classes row", record.dataset, run_dir.name
            )
        pair = (
            full_ood.get(_pair_key(record)) if record.split == "iid" and record.k is None else None
        )
        rows.extend(score_run(run_dir, config, ood_classes.get(record.dataset), pair))
        logger.info("scored %s", run_dir.name)
    return to_frame(rows)


def _check_same_cells(a: RunPredictions, b: RunPredictions) -> None:
    if a.barcodes != b.barcodes:
        raise ScoringError(
            f"{a.record.run_id} and {b.record.run_id} did not predict the same test cells "
            "in the same order"
        )
    if [a.labels[i] for i in a.y_true] != [b.labels[i] for i in b.y_true]:
        raise ScoringError(f"{a.record.run_id} and {b.record.run_id} disagree on the true labels")


def compare_gaps(
    iid_a: Path, ood_a: Path, iid_b: Path, ood_b: Path, config: ScoringConfig
) -> Difference:
    """Robustness gap of model A minus that of model B, with a bootstrap interval.

    Both gaps are macro-F1 over the classes with OOD test support. The IID and the OOD
    test sets are resampled independently, and on each side both models are scored on the
    same resampled cells.

    Raises:
        ScoringError: if the two models did not predict the same cells on either side.
    """
    runs = [load_run(d) for d in (iid_a, ood_a, iid_b, ood_b)]
    run_iid_a, run_ood_a, run_iid_b, run_ood_b = runs
    _check_same_cells(run_iid_a, run_iid_b)
    _check_same_cells(run_ood_a, run_ood_b)
    classes = run_ood_a.supported(np.arange(len(run_ood_a.barcodes), dtype=np.int64))
    return paired_gap_difference(
        macro_f1_statistic(run_iid_a, classes),
        macro_f1_statistic(run_ood_a, classes),
        macro_f1_statistic(run_iid_b, classes),
        macro_f1_statistic(run_ood_b, classes),
        len(run_iid_a.barcodes),
        len(run_ood_a.barcodes),
        n_resamples=config.bootstrap.n_resamples,
        confidence=config.bootstrap.confidence,
        seed=config.bootstrap.seed,
    )


def compare_runs(run_dir_a: Path, run_dir_b: Path, config: ScoringConfig) -> Difference:
    """Paired bootstrap of macro-F1, run A minus run B, over their shared test set.

    Macro-F1 is averaged over the classes with test support, as in the `test` scope.

    Raises:
        ScoringError: if the two runs did not predict the same cells with the same labels.
    """
    a, b = load_run(run_dir_a), load_run(run_dir_b)
    _check_same_cells(a, b)
    classes = a.supported(np.arange(len(a.barcodes), dtype=np.int64))
    return paired_bootstrap(
        macro_f1_statistic(a, classes),
        macro_f1_statistic(b, classes),
        len(a.barcodes),
        n_resamples=config.bootstrap.n_resamples,
        confidence=config.bootstrap.confidence,
        seed=config.bootstrap.seed,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score saved predictions into the summary.")
    parser.add_argument("--config", type=Path, required=True, help="scoring config YAML")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_scoring_config(args.config)
    frame = build_summary(config)
    write_summary(frame, config.summary_path)
    logger.info(
        "wrote %s: %d rows from %d runs", config.summary_path, len(frame), frame["run_id"].nunique()
    )


if __name__ == "__main__":
    main()
