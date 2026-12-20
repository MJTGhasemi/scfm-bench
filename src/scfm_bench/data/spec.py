"""Typed configuration of the data build (`configs/data.yaml` and `configs/datasets/*.yaml`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from scfm_bench.config import ConfigError, Strict, read_yaml_mapping

FileRole = Literal[
    "h5ad",
    "matrix",
    "genes",
    "barcodes",
    "cell_metadata",
    "gtf",
    # Single Cell Portal study SCP424 (loader `scp_ding`): a UMI and a read count matrix,
    # each with its cell and gene names, the label table, and the authors' other files.
    "umi_matrix",
    "umi_cells",
    "umi_genes",
    "read_matrix",
    "read_cells",
    "read_genes",
    "labels",
    "count_metadata",
    "name_map",
    "readme",
]
Loader = Literal["scib_h5ad", "scxa_mtx", "scp_ding"]
NativeGeneId = Literal["gene_symbol", "ensembl_id"]


class SourceFile(Strict):
    """One source file. `sha256` is pinned after the first verified download.

    A `manual` file cannot be fetched without a sign-in: a person downloads it from `url`
    (the page that offers it) and places it in the raw directory under `filename`. The
    build verifies it like any other file and never contacts `url`.
    """

    role: FileRole
    url: str = Field(pattern=r"^https://")
    filename: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    manual: bool = False


class DatasetSpec(Strict):
    """Where a dataset comes from and how its columns map onto the common schema."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9-]+$")
    title: str
    loader: Loader
    source_page: str
    licence: str
    licence_url: str
    citations: list[str] = Field(min_length=1)
    sources: list[SourceFile] = Field(min_length=1)
    native_gene_id: NativeGeneId
    label_col: str
    donor_col: str
    batch_col: str
    # Counts are checked, and rounded or dropped, per value of this source column.
    count_group_col: str
    # Source batch value -> schema batch value (for example inDrop donors -> "indrop").
    batch_map: dict[str, str] = Field(default_factory=dict)
    # Output obs column -> source obs column, carried along unchanged.
    extra_obs: dict[str, str] = Field(default_factory=dict)
    # Count group -> reason. These groups are in normalized units and are never accepted.
    drop_count_groups: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_roles(self) -> DatasetSpec:
        roles = [source.role for source in self.sources]
        if len(set(roles)) != len(roles):
            raise ValueError(f"each file role may appear once per dataset, found {roles}")
        return self

    def source(self, role: FileRole) -> SourceFile:
        """Return the file with `role`.

        Raises:
            ConfigError: if the dataset declares no such file.
        """
        for source in self.sources:
            if source.role == role:
                return source
        raise ConfigError(f"dataset {self.name!r} has no source file with role {role!r}")


class DataConfig(Strict):
    """The whole data build: shared rules plus one spec per dataset."""

    data_dir: Path
    gene_annotation: SourceFile
    gene_annotation_label: str
    min_cells_per_type: int = Field(gt=0)
    max_cells: int = Field(gt=0)
    subsample_seed: int
    # A count group whose per-cell totals vary less than this (coefficient of variation)
    # sums to a constant per cell, so it is normalized data and is dropped.
    normalized_total_cv_max: float = Field(gt=0, lt=1)
    datasets: list[DatasetSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self) -> DataConfig:
        names = [dataset.name for dataset in self.datasets]
        if len(set(names)) != len(names):
            raise ValueError(f"dataset names must be unique, found {names}")
        return self

    def dataset(self, name: str) -> DatasetSpec:
        """Return the spec called `name`.

        Raises:
            ConfigError: if no dataset has that name.
        """
        for dataset in self.datasets:
            if dataset.name == name:
                return dataset
        known = [dataset.name for dataset in self.datasets]
        raise ConfigError(f"unknown dataset {name!r}; expected one of {known}")

    def build_sha256(self, name: str) -> str:
        """Hash of everything that determines the processed file of dataset `name`."""
        payload = self.model_dump(mode="json", exclude={"datasets", "data_dir"})
        payload["dataset"] = self.dataset(name).model_dump(mode="json")
        # `manual` was added after v1.0. It is left out of the hash when unset, so the
        # build hashes recorded for the v1.0 datasets stay what they were.
        for source in (payload["gene_annotation"], *payload["dataset"]["sources"]):
            if not source["manual"]:
                del source["manual"]
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def raw_path(self, group: str, source: SourceFile) -> Path:
        return self.data_dir / "raw" / group / source.filename

    def processed_path(self, name: str) -> Path:
        return self.data_dir / "processed" / f"{name}.h5ad"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"


def load_data_config(path: Path) -> DataConfig:
    """Load the data config; `datasets` holds paths relative to the config's directory.

    Raises:
        ConfigError: if a file is missing, is not a YAML mapping, or fails validation.
    """
    raw = read_yaml_mapping(path)
    refs = raw.get("datasets")
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        raise ConfigError(f"{path}: 'datasets' must be a list of YAML paths, found {refs!r}")
    raw["datasets"] = [read_yaml_mapping(path.parent / ref) for ref in refs]
    try:
        return DataConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc
