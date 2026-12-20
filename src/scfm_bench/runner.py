"""One run = (dataset, split, model, regime, k, seed) -> predictions.parquet + run.json.

Usage: python -m scfm_bench.runner --config configs/smoke.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import anndata as ad
import numpy as np
import pandas as pd
from anndata import AnnData
from pydantic import ValidationError

from scfm_bench.config import (
    ConfigError,
    H5adDatasetConfig,
    ModelConfig,
    RunConfig,
    SplitName,
    Strict,
    SyntheticDatasetConfig,
    compose_run_config,
    load_run_config,
    read_yaml_mapping,
)
from scfm_bench.data.schema import LABEL_COL, validate_adata
from scfm_bench.data.synthetic import make_synthetic_adata, make_synthetic_ood_split
from scfm_bench.models.base import CellTypeModel, FloatArray
from scfm_bench.models.registry import build_model, model_class
from scfm_bench.models.selection import single_candidate_params
from scfm_bench.provenance import (
    RunRecord,
    Timings,
    adata_sha256,
    file_sha256,
    git_state,
    gpu_reset_peak,
    gpu_usage,
    hardware,
    package_versions,
)
from scfm_bench.splits.checks import check_barcodes_known, check_labels_in_train
from scfm_bench.splits.files import read_fewshot_train, read_meta, read_split
from scfm_bench.splits.split import Split

logger = logging.getLogger(__name__)

PREDICTIONS_FILE = "predictions.parquet"
RUN_RECORD_FILE = "run.json"
STATUS_COMPLETE = "complete"
PROBA_PREFIX = "proba__"
PROBA_SUM_TOLERANCE = 1e-6
DEFAULT_RESULTS_DIR = Path("results/runs")
DEFAULT_COMPUTE_CONFIG = Path("configs/compute.yaml")


class ComputeConfig(Strict):
    """The rented GPU's price (`configs/compute.yaml`)."""

    gpu_hourly_usd: float


def load_compute_config(path: Path) -> ComputeConfig:
    """Read and validate the compute config.

    Raises:
        ConfigError: if the file is missing or invalid.
    """
    try:
        return ComputeConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc


@dataclass(frozen=True)
class RunOutcome:
    run_dir: Path
    skipped: bool


def make_run_id(config: RunConfig, seed: int) -> str:
    """Readable, unique id: the grid coordinates plus a short hash of the full config."""
    k = "full" if config.k is None else str(config.k)
    return (
        f"{config.dataset.name}__{config.split}__{config.model.name}__{config.regime}"
        f"__k{k}__seed{seed}__{config.sha256()[:8]}"
    )


def is_complete(run_dir: Path) -> bool:
    """True when `run_dir` holds predictions and a run record marked complete."""
    record_path = run_dir / RUN_RECORD_FILE
    if not record_path.is_file() or not (run_dir / PREDICTIONS_FILE).is_file():
        return False
    try:
        record = RunRecord.model_validate_json(record_path.read_text())
    except ValidationError:
        return False
    return record.status == STATUS_COMPLETE


def predictions_intact(run_dir: Path) -> bool:
    """True when a complete run's saved predictions have the hash its record holds."""
    record = RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())
    return file_sha256(run_dir / PREDICTIONS_FILE) == record.predictions_sha256


def check_resumable(run_dir: Path) -> bool:
    """Whether the run in `run_dir` is done and can be skipped.

    Returns:
        True for a complete run whose predictions pass their hash check; False when the
        run is missing or incomplete and has to be made.

    Raises:
        ValueError: if the run is marked complete but its predictions do not match the
            hash in `run.json`. Nothing is deleted: removing a result needs approval.
    """
    if not is_complete(run_dir):
        return False
    if not predictions_intact(run_dir):
        raise ValueError(
            f"{run_dir} is marked complete, but {PREDICTIONS_FILE} does not match the hash "
            f"in {RUN_RECORD_FILE}; the predictions were changed after the run. Nothing was "
            "deleted or rerun: remove the directory deliberately to make the run again"
        )
    return True


@dataclass(frozen=True)
class LoadedData:
    adata: AnnData
    split: Split
    data_sha256: str
    # Few-shot runs only: the whole train side that `split.train` was drawn from.
    train_pool: tuple[str, ...] | None = None


def _load_synthetic(config: RunConfig, dataset: SyntheticDatasetConfig) -> tuple[AnnData, Split]:
    if config.split != "ood":
        raise ValueError(
            f"the synthetic dataset provides only the 'ood' split, found {config.split!r}"
        )
    if config.k is not None:
        raise ValueError("the synthetic dataset has no few-shot subsets; expected k to be null")
    adata = make_synthetic_adata(dataset)
    return adata, make_synthetic_ood_split(adata)


def _load_h5ad(
    config: RunConfig, dataset: H5adDatasetConfig, seed: int
) -> tuple[AnnData, Split, tuple[str, ...] | None]:
    if not dataset.path.is_file():
        raise ValueError(f"dataset file not found: {dataset.path}; run `make data`")
    split = read_split(dataset.splits_dir, config.split)
    train_pool = None
    if config.k is not None:
        if config.split != "ood":
            raise ValueError(
                f"few-shot subsets are drawn from the 'ood' train side only, "
                f"found split {config.split!r} with k={config.k}"
            )
        train = read_fewshot_train(dataset.splits_dir, config.k, seed)
        train_pool = split.train
        split = Split(
            name=f"ood-k{config.k}-seed{seed}", train=train, val=split.val, test=split.test
        )
    return ad.read_h5ad(dataset.path), split, train_pool


def load_dataset(config: RunConfig, seed: int) -> LoadedData:
    """Load the dataset and the requested split (the few-shot train subset when `k` is set).

    For real datasets the split files are read from disk and verified: the data must be
    the data the splits were frozen on, and test and val labels must be a subset of train
    labels.

    Raises:
        ValueError: for a split or `k` the dataset does not provide, a missing file, or
            data whose hash differs from the one recorded with the splits.
        SplitError: if a split file is missing, was modified, or breaks a leakage rule.
    """
    dataset = config.dataset
    if isinstance(dataset, SyntheticDatasetConfig):
        adata, split = _load_synthetic(config, dataset)
        train_pool = None
        data_sha256 = adata_sha256(adata)
    else:
        adata, split, train_pool = _load_h5ad(config, dataset, seed)
        validate_adata(adata)
        data_sha256 = adata_sha256(adata)
        frozen_on = read_meta(dataset.splits_dir).data_sha256
        if data_sha256 != frozen_on:
            raise ValueError(
                f"{dataset.path} has data hash {data_sha256}, but the splits in "
                f"{dataset.splits_dir} were frozen on {frozen_on}"
            )
    check_barcodes_known(adata.obs, split)
    check_labels_in_train(adata.obs, split)
    return LoadedData(adata, split, data_sha256, train_pool)


def strip_labels(adata: AnnData) -> AnnData:
    """Copy `adata` without the label column, so a model cannot read test labels."""
    stripped = adata.copy()
    del stripped.obs[LABEL_COL]
    return stripped


def build_predictions(
    barcodes: Sequence[str], y_true: Sequence[str], classes: Sequence[str], proba: FloatArray
) -> pd.DataFrame:
    """Assemble and validate the predictions table.

    Columns: barcode, y_true, y_pred, then one `proba__<class>` column per class.

    Raises:
        ValueError: if probabilities have the wrong shape, are not finite, fall outside
            [0, 1], or do not sum to 1 per row; or if classes are empty or repeated.
    """
    if not classes or len(set(classes)) != len(classes):
        raise ValueError(f"model classes must be non-empty and unique, found {list(classes)}")
    expected = (len(barcodes), len(classes))
    if proba.shape != expected:
        raise ValueError(f"probabilities have shape {proba.shape}, expected {expected}")
    if not np.isfinite(proba).all() or proba.min() < 0 or proba.max() > 1:
        raise ValueError("probabilities must be finite and within [0, 1]")
    worst = float(np.abs(proba.sum(axis=1) - 1).max())
    if worst > PROBA_SUM_TOLERANCE:
        raise ValueError(f"probability rows must sum to 1; worst deviation is {worst:.3g}")

    table = pd.DataFrame(
        {
            "barcode": list(barcodes),
            "y_true": list(y_true),
            "y_pred": [classes[j] for j in proba.argmax(axis=1)],
        }
    )
    for j, name in enumerate(classes):
        table[f"{PROBA_PREFIX}{name}"] = proba[:, j]
    return table


def few_shot_model_config(
    config: RunConfig, seed: int, results_dir: Path
) -> tuple[ModelConfig, str | None]:
    """The model config of a few-shot run, and the full-data run its hyperparameters come from.

    A few-shot run receives no validation labels (docs/DECISIONS.md, Stage 2), so it cannot
    select hyperparameters. Its grid is replaced by the single candidate that the
    full-data run of the same model, dataset, split and seed selected. A model without a
    grid is returned unchanged.

    Raises:
        ValueError: if the model runs on full data only, or the full-data run is not
            complete or recorded no selected hyperparameters.
    """
    if not model_class(config.model).supports_few_shot:
        raise ValueError(
            f"model kind {config.model.kind!r} runs on full training data only, found k={config.k}"
        )
    if not config.model.params.get("grid"):
        return config.model, None
    full_id = make_run_id(config.model_copy(update={"k": None}), seed)
    full_dir = results_dir / full_id
    if not is_complete(full_dir):
        raise ValueError(
            f"a few-shot run takes its hyperparameters from the full-data run {full_id}, "
            f"which is not complete under {results_dir}; run it first"
        )
    record = RunRecord.model_validate_json((full_dir / RUN_RECORD_FILE).read_text())
    if record.selected_params is None:
        raise ValueError(f"{full_dir / RUN_RECORD_FILE} records no selected hyperparameters")
    params = single_candidate_params(config.model.params, record.selected_params)
    return config.model.model_copy(update={"params": params}), full_id


@dataclass(frozen=True)
class FitOutcome:
    predictions: pd.DataFrame
    fit_s: float
    predict_s: float
    val_labels_given: bool
    n_unlabelled: int


def _fit_and_predict(
    model: CellTypeModel, adata: AnnData, split: Split, train_pool: tuple[str, ...] | None
) -> FitOutcome:
    """Fit on the train side and predict the label-stripped test side.

    With `train_pool` set the run is few-shot: the model gets no validation set, and only
    a semi-supervised model gets the pool, without labels.
    """
    few_shot = train_pool is not None
    train = adata[list(split.train)].copy()
    val = None if few_shot else adata[list(split.val)].copy()
    unlabelled = None
    if train_pool is not None and model.uses_unlabelled:
        unlabelled = strip_labels(adata[list(train_pool)])
        validate_adata(unlabelled, require_labels=False)
    test = adata[list(split.test)].copy()
    y_true = test.obs[LABEL_COL].astype(str).tolist()
    unlabelled_test = strip_labels(test)
    validate_adata(unlabelled_test, require_labels=False)

    start = time.perf_counter()
    model.fit(train, val, unlabelled)
    fit_s = time.perf_counter() - start

    start = time.perf_counter()
    proba = model.predict_proba(unlabelled_test)
    predict_s = time.perf_counter() - start

    predictions = build_predictions(list(test.obs_names), y_true, model.classes_, proba)
    return FitOutcome(
        predictions=predictions,
        fit_s=fit_s,
        predict_s=predict_s,
        val_labels_given=val is not None,
        n_unlabelled=0 if unlabelled is None else unlabelled.n_obs,
    )


def run(
    config: RunConfig,
    seed: int,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    concurrent_jobs: int = 1,
    compute_config: Path = DEFAULT_COMPUTE_CONFIG,
) -> RunOutcome:
    """Execute one run, or skip it if it is complete and its predictions pass their hash check.

    `concurrent_jobs` is recorded only: the number of runs the caller executes at once.
    For a model that uses the GPU, GPU fields are recorded with the price in
    `compute_config`.

    Outputs are written to a temporary directory and renamed into place, so an
    interrupted run never leaves a directory that looks complete.

    Raises:
        ValueError: on an invalid dataset, split, model kind or model output, or a
            few-shot run whose full-data run is missing (see `few_shot_model_config`),
            a regime the model does not implement, or an existing complete run whose
            predictions fail their hash check (see `check_resumable`).
        ConfigError: if a GPU model runs and the compute config is missing or invalid.
    """
    kind = model_class(config.model)
    if config.regime not in kind.regimes:
        raise ValueError(
            f"model kind {config.model.kind!r} implements regimes {sorted(kind.regimes)}, "
            f"found {config.regime!r}"
        )
    run_id = make_run_id(config, seed)
    run_dir = results_dir / run_id
    if check_resumable(run_dir):
        logger.info("skip %s: already complete, predictions match their hash", run_id)
        return RunOutcome(run_dir, skipped=True)

    model_config, hyperparameters_from = config.model, None
    if config.k is not None:
        model_config, hyperparameters_from = few_shot_model_config(config, seed, results_dir)

    hourly_usd = load_compute_config(compute_config).gpu_hourly_usd if kind.uses_gpu else None
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    if kind.uses_gpu:
        gpu_reset_peak()
    total_start = time.perf_counter()
    loaded = load_dataset(config, seed)
    adata, split = loaded.adata, loaded.split
    load_data_s = time.perf_counter() - total_start

    model = build_model(model_config, seed)
    model.few_shot_k = config.k
    fitted = _fit_and_predict(model, adata, split, loaded.train_pool)
    predictions = fitted.predictions

    results_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp-{run_id}-", dir=results_dir))
    tmp_dir.chmod(0o755)  # mkdtemp creates it owner-only
    try:
        predictions.to_parquet(tmp_dir / PREDICTIONS_FILE, index=False)
        git_sha, git_dirty = git_state()
        total_s = time.perf_counter() - total_start
        gpu = None if hourly_usd is None else gpu_usage(total_s, hourly_usd)
        record = RunRecord(
            run_id=run_id,
            status=STATUS_COMPLETE,
            started_at_utc=started_at,
            dataset=config.dataset.name,
            split=config.split,
            model=config.model.name,
            regime=config.regime,
            k=config.k,
            seed=seed,
            config=config.model_dump(mode="json"),
            config_sha256=config.sha256(),
            data_sha256=loaded.data_sha256,
            split_sha256=split.sha256(),
            predictions_sha256=file_sha256(tmp_dir / PREDICTIONS_FILE),
            git_sha=git_sha,
            git_dirty=git_dirty,
            n_train=len(split.train),
            n_val=len(split.val) if fitted.val_labels_given else 0,
            n_test=len(split.test),
            classes=list(model.classes_),
            packages=package_versions(),
            hardware=hardware(),
            timings=Timings(
                load_data_s=load_data_s,
                fit_s=fitted.fit_s,
                predict_s=fitted.predict_s,
                total_s=total_s,
            ),
            selected_params=model.selected_params_ or None,
            selection=model.selection_ or None,
            hyperparameters_from=hyperparameters_from,
            val_labels_given=fitted.val_labels_given,
            n_unlabelled=fitted.n_unlabelled,
            fit_info=model.fit_info_,
            concurrent_jobs=concurrent_jobs,
            gpu=gpu,
        )
        (tmp_dir / RUN_RECORD_FILE).write_text(json.dumps(record.model_dump(), indent=2) + "\n")
        if run_dir.exists():
            logger.warning("replacing incomplete run directory %s", run_dir)
            shutil.rmtree(run_dir)
        tmp_dir.rename(run_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info("done %s: %d test cells predicted", run_id, len(predictions))
    return RunOutcome(run_dir, skipped=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one benchmark cell and save its outputs.")
    parser.add_argument("--config", type=Path, help="run config YAML")
    parser.add_argument("--dataset", type=Path, help="dataset YAML, with --model and --regime")
    parser.add_argument("--model", type=Path, help="model YAML, with --dataset and --regime")
    parser.add_argument("--regime", help="with --dataset and --model")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--split", choices=get_args(SplitName), help="override the config")
    parser.add_argument("--k", type=int, help="override the config: few-shot cells per class")
    parser.add_argument(
        "--concurrent-jobs", type=int, default=1, help="recorded: runs executing at once"
    )
    parser.add_argument(
        "--compute-config", type=Path, default=DEFAULT_COMPUTE_CONFIG, help="GPU price"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parts = (args.dataset, args.model, args.regime)
    if args.config is not None and not any(parts):
        config = load_run_config(args.config)
    elif args.config is None and all(parts) and args.split is not None:
        config = compose_run_config(args.dataset, args.model, split=args.split, regime=args.regime)
    else:
        parser.error("give either --config, or all of --dataset, --model, --regime and --split")
    overrides = {"split": args.split, "k": args.k}
    # Validated again so an override cannot bypass the config rules; it changes the hash.
    config = RunConfig.model_validate(
        {**config.model_dump(), **{key: v for key, v in overrides.items() if v is not None}}
    )
    outcome = run(config, args.seed, args.results_dir, args.concurrent_jobs, args.compute_config)
    logger.info("%s -> %s", "skipped" if outcome.skipped else "wrote", outcome.run_dir)


if __name__ == "__main__":
    main()
