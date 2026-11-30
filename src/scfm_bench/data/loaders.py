"""Read each source format into one in-memory shape, before any filtering."""

from __future__ import annotations

import gzip
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import pandas as pd
from scipy import io, sparse

from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.data.spec import DatasetSpec, FileRole


class SourceFormatError(ValueError):
    """Raised when a source file does not have the structure its loader expects."""


@dataclass(frozen=True)
class RawDataset:
    """Source values as published: cells by genes, with the source's own columns."""

    values: sparse.csr_matrix
    obs: pd.DataFrame  # indexed by barcode
    gene_ids: list[str]


PathOf = Callable[[FileRole], Path]


def _required_columns(spec: DatasetSpec) -> list[str]:
    columns = [spec.label_col, spec.donor_col, spec.batch_col, spec.count_group_col]
    columns += list(spec.extra_obs.values())
    return list(dict.fromkeys(columns))


def _check_columns(spec: DatasetSpec, found: list[str], where: Path) -> None:
    missing = [column for column in _required_columns(spec) if column not in found]
    if missing:
        raise SourceFormatError(f"{where}: expected obs columns {missing}, found {found}")


def load_scib_h5ad(spec: DatasetSpec, path_of: PathOf) -> RawDataset:
    """Load an scIB integration-task file; counts are in `layers["counts"]`.

    Raises:
        SourceFormatError: if the counts layer or a configured obs column is missing.
    """
    path = path_of("h5ad")
    adata = ad.read_h5ad(path)
    if COUNTS_LAYER not in adata.layers:
        raise SourceFormatError(
            f"{path}: expected layers[{COUNTS_LAYER!r}], found {list(adata.layers.keys())}"
        )
    _check_columns(spec, list(adata.obs.columns), path)
    return RawDataset(
        values=sparse.csr_matrix(adata.layers[COUNTS_LAYER]),
        obs=adata.obs[_required_columns(spec)].copy(),
        gene_ids=[str(gene) for gene in adata.var_names],
    )


def _read_lines(path: Path) -> list[str]:
    with gzip.open(path, "rt") as handle:
        return [line.split("\t")[0].strip() for line in handle if line.strip()]


def load_scxa_mtx(spec: DatasetSpec, path_of: PathOf) -> RawDataset:
    """Load a Single Cell Expression Atlas experiment: genes-by-cells MatrixMarket file,
    gene and barcode lists, and a per-cell metadata table keyed by `id`.

    Cells of the matrix that have no metadata row keep null metadata, so the build can
    count and drop them.

    Raises:
        SourceFormatError: if the matrix shape disagrees with the gene and barcode
            lists, metadata IDs repeat, or a configured column is missing.
    """
    genes = _read_lines(path_of("genes"))
    barcodes = _read_lines(path_of("barcodes"))
    matrix_path = path_of("matrix")
    matrix = io.mmread(str(matrix_path))
    if matrix.shape != (len(genes), len(barcodes)):
        raise SourceFormatError(
            f"{matrix_path}: expected shape (genes, cells) = ({len(genes)}, {len(barcodes)}), "
            f"found {matrix.shape}"
        )
    metadata_path = path_of("cell_metadata")
    header = pd.read_csv(metadata_path, sep="\t", nrows=0)
    _check_columns(spec, list(header.columns), metadata_path)
    # The table repeats some column names; pandas keeps the first under the plain name.
    metadata = pd.read_csv(
        metadata_path, sep="\t", usecols=["id", *_required_columns(spec)], dtype=str
    )
    if not metadata["id"].is_unique:
        raise SourceFormatError(f"{metadata_path}: expected unique cell IDs, found duplicates")
    obs = metadata.set_index("id").reindex(barcodes)
    obs.index.name = "barcode"
    return RawDataset(
        values=sparse.csr_matrix(sparse.coo_matrix(matrix).T), obs=obs, gene_ids=genes
    )


LOADERS: dict[str, Callable[[DatasetSpec, PathOf], RawDataset]] = {
    "scib_h5ad": load_scib_h5ad,
    "scxa_mtx": load_scxa_mtx,
}
