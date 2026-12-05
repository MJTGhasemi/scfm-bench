"""What a run record needs to be traceable: code version, data hash, packages, hardware."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from anndata import AnnData
from pydantic import BaseModel, ConfigDict
from scipy import sparse

from scfm_bench.data.schema import COUNTS_LAYER, LABEL_COL

logger = logging.getLogger(__name__)

TRACKED_PACKAGES = (
    "scfm-bench",
    "anndata",
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "scipy",
    "scikit-learn",
    "scanpy",
    "lightgbm",
)
# Installed only with an extra (`uv sync --extra scvi`) or in the scGPT environment
# (`envs/scgpt`); recorded when present.
OPTIONAL_PACKAGES = ("scvi-tools", "torch", "scgpt", "flash-attn")
_REPO_DIR = Path(__file__).resolve().parent


class Timings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_data_s: float
    fit_s: float
    predict_s: float
    total_s: float


class RunRecord(BaseModel):
    """The contents of `run.json`. A run counts as done only when `status` is "complete"."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    started_at_utc: str
    dataset: str
    split: str
    model: str
    regime: str
    k: int | None
    seed: int
    config: dict[str, Any]
    config_sha256: str
    data_sha256: str
    split_sha256: str
    predictions_sha256: str
    git_sha: str | None
    git_dirty: bool | None
    n_train: int
    n_val: int
    n_test: int
    classes: list[str]
    packages: dict[str, str]
    hardware: dict[str, Any]
    timings: Timings
    # Added in Stage 4; the defaults describe the runs written before it.
    # Hyperparameters in use, and the validation score of every candidate tried.
    selected_params: dict[str, Any] | None = None
    selection: list[dict[str, Any]] | None = None
    # Few-shot runs: the full-data run the hyperparameters were taken from.
    hyperparameters_from: str | None = None
    # False for few-shot runs, which receive no validation labels.
    val_labels_given: bool = True
    # Cells given without labels to a semi-supervised model (few-shot B5).
    n_unlabelled: int = 0
    fit_info: dict[str, Any] = {}
    # How many runner processes the grid ran at once. Above 1 the timings are contended:
    # they include competition for cores and are not a clean cost measurement.
    concurrent_jobs: int = 1
    # Added in Stage 5, for models that run on the GPU: device, peak memory, GPU-hours and
    # cost (see `gpu_usage`). None for CPU models.
    gpu: dict[str, Any] | None = None


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=_REPO_DIR, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("git %s failed, recording null: %s", " ".join(args), exc)
        return None
    return done.stdout.strip()


def git_state() -> tuple[str | None, bool | None]:
    """Return (commit SHA, whether tracked files have uncommitted changes).

    Both are None when the code is not running from a git checkout with a commit.
    """
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        return None, None
    status = _git("status", "--porcelain", "--untracked-files=no")
    return sha, None if status is None else bool(status)


def package_versions() -> dict[str, str]:
    """Installed versions of Python and the packages that can change a result."""
    versions = {"python": platform.python_version()}
    versions.update({name: metadata.version(name) for name in TRACKED_PACKAGES})
    for name in OPTIONAL_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def hardware() -> dict[str, Any]:
    """Machine description. GPU fields are added with the GPU models in Stage 5."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3, 1),
    }


def gpu_reset_peak() -> None:
    """Start peak-memory accounting for a GPU run. Imports torch, so call it for GPU models only."""
    import torch

    torch.cuda.reset_peak_memory_stats()


def _nvidia_driver() -> str | None:
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("nvidia-smi failed, recording no driver version: %s", exc)
        return None
    return done.stdout.strip().splitlines()[0]


def gpu_usage(wall_s: float, hourly_usd: float) -> dict[str, Any]:
    """Device, peak memory since `gpu_reset_peak`, and the cost of `wall_s` seconds of GPU.

    Raises:
        RuntimeError: if CUDA is not available.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("gpu_usage called without a CUDA device")
    gib = 1024**3
    props = torch.cuda.get_device_properties(0)
    hours = wall_s / 3600
    return {
        "device": torch.cuda.get_device_name(0),
        "total_memory_gb": round(props.total_memory / gib, 2),
        "driver": _nvidia_driver(),
        "cuda_runtime": torch.version.cuda,
        "peak_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / gib, 3),
        "peak_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / gib, 3),
        "gpu_hours": hours,
        "hourly_usd": hourly_usd,
        "cost_usd": hours * hourly_usd,
    }


def adata_sha256(adata: AnnData) -> str:
    """Hash of raw counts, barcodes, gene names and labels."""
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER])
    counts.sort_indices()
    digest = hashlib.sha256()
    digest.update(repr(counts.shape).encode())
    for array in (counts.indptr, counts.indices, counts.data):
        digest.update(np.ascontiguousarray(array, dtype=np.int64).tobytes())
    for names in (adata.obs_names, adata.var_names, adata.obs[LABEL_COL].astype(str)):
        digest.update("\n".join(names).encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """Hash of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
