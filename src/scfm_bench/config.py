"""Typed, validated configuration loaded from `configs/*.yaml`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SplitName = Literal["iid", "ood"]
# Few-shot (R4 in the plan) is any regime with `k` set, not a regime of its own.
Regime = Literal["scratch", "zero_shot_knn", "linear_probe", "fine_tune"]


class ConfigError(ValueError):
    """Raised when a config file is missing, unreadable or invalid."""


class Strict(BaseModel):
    """Base for config models: unknown keys are errors and instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticDatasetConfig(Strict):
    """Parameters of the synthetic fixture (see `data/synthetic.py`)."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    kind: Literal["synthetic"]
    n_cells: int = Field(gt=0)
    n_genes: int = Field(gt=0)
    n_classes: int = Field(ge=2)
    n_donors: int = Field(ge=3)
    seed: int


class H5adDatasetConfig(Strict):
    """A processed dataset (`make data`) with frozen split files (`make splits`).

    Paths are relative to the working directory, which is the repo root for every command.
    """

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    kind: Literal["h5ad"]
    path: Path
    splits_dir: Path


DatasetConfig = Annotated[SyntheticDatasetConfig | H5adDatasetConfig, Field(discriminator="kind")]


class ModelConfig(Strict):
    """Which model to build (`kind` is a key of the model registry) and its parameters."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    kind: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class RunConfig(Strict):
    """One cell of the experiment grid, minus the seed."""

    dataset: DatasetConfig
    model: ModelConfig
    split: SplitName
    regime: Regime
    k: int | None = Field(default=None, gt=0)

    def sha256(self) -> str:
        """Hash of the fully resolved config, stable across key order and file layout."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file that must hold a mapping.

    Raises:
        ConfigError: if the file is missing, is not valid YAML, or is not a mapping.
    """
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"{path}: expected a YAML mapping, found {type(loaded).__name__}")
    return loaded


def compose_run_config(
    dataset_path: Path, model_path: Path, *, split: str, regime: str, k: int | None = None
) -> RunConfig:
    """Build a run config from a dataset file, a model file and the grid coordinates.

    Raises:
        ConfigError: if a file is missing, is not a YAML mapping, or fails validation.
    """
    raw = {
        "dataset": read_yaml_mapping(dataset_path),
        "model": read_yaml_mapping(model_path),
        "split": split,
        "regime": regime,
        "k": k,
    }
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{dataset_path} with {model_path} failed validation:\n{exc}") from exc


def load_run_config(path: Path) -> RunConfig:
    """Load a run config, resolving its `dataset` and `model` file references.

    The `dataset` and `model` values are paths relative to the run config's directory.

    Raises:
        ConfigError: if a file is missing, is not a YAML mapping, or fails validation.
    """
    raw = read_yaml_mapping(path)
    for key in ("dataset", "model"):
        ref = raw.get(key)
        if not isinstance(ref, str):
            raise ConfigError(f"{path}: {key!r} must be a path to a YAML file, found {ref!r}")
        raw[key] = read_yaml_mapping(path.parent / ref)
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc
