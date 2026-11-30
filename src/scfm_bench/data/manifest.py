"""`data/manifest.json`: where each dataset came from and what the build did to it."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError


class ManifestError(ValueError):
    """Raised when the manifest file exists but cannot be read."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRecord(_Record):
    role: str
    url: str
    filename: str
    size_bytes: int
    sha256: str
    md5: str
    downloaded_at_utc: str


class CountGroupRecord(_Record):
    group: str
    n_cells: int
    n_nonzero: int
    noninteger_share: float
    max_abs_deviation: float
    rounded_to_zero_share: float
    min_nonzero: float
    total_change_share: float
    total_cv: float
    action: str
    reason: str


class GeneCoverageRecord(_Record):
    annotation: str
    n_genes: int
    n_with_gene_symbol: int
    n_with_ensembl_id: int
    n_ambiguous: int
    share_genes_with_gene_symbol: float
    share_genes_with_ensembl_id: float
    share_counts_with_gene_symbol: float
    share_counts_with_ensembl_id: float


class DatasetRecord(_Record):
    name: str
    title: str
    source_page: str
    licence: str
    licence_url: str
    citations: list[str]
    notes: list[str]
    build_sha256: str
    built_at_utc: str
    sources: list[SourceRecord]
    processed_file: str
    # Hash of counts, barcodes, gene names and labels (`provenance.adata_sha256`).
    data_sha256: str
    native_gene_id: str
    n_cells_source: int
    n_genes_source: int
    n_cells: int
    n_genes: int
    count_groups: list[CountGroupRecord]
    n_cells_dropped_count_policy: int
    n_cells_dropped_unlabelled: int
    n_cells_dropped_zero_counts: int
    dropped_cell_types: dict[str, int]
    n_cells_dropped_subsample: int
    cells_per_cell_type: dict[str, int]
    cells_per_donor: dict[str, int]
    cells_per_batch: dict[str, int]
    extra_obs: dict[str, dict[str, int]]
    gene_coverage: GeneCoverageRecord


class Manifest(_Record):
    gene_annotation: SourceRecord | None = None
    datasets: dict[str, DatasetRecord] = {}


def read_manifest(path: Path) -> Manifest:
    """Read the manifest, or return an empty one if the file does not exist.

    Raises:
        ManifestError: if the file exists but does not match the manifest schema.
    """
    if not path.is_file():
        return Manifest()
    try:
        return Manifest.model_validate_json(path.read_text())
    except ValidationError as exc:
        raise ManifestError(f"{path} is not a valid manifest:\n{exc}") from exc


def write_manifest(manifest: Manifest, path: Path) -> None:
    """Write the manifest through a temporary file, with datasets in name order."""
    ordered = Manifest(
        gene_annotation=manifest.gene_annotation,
        datasets=dict(sorted(manifest.datasets.items())),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(ordered.model_dump_json(indent=2) + "\n")
    os.replace(tmp, path)
