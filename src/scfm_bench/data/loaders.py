"""Read each source format into one in-memory shape, before any filtering."""

from __future__ import annotations

import gzip
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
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


# Columns `load_scp_ding` builds; dataset configs refer to them by these names.
DING_LIBRARY_COL = "Library"
DING_COUNT_SOURCE_COL = "CountSource"
_DING_GENE = re.compile(r"^(ENSG\d+)_(.+)$")


def _plain_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _unique(names: list[str], what: str, where: Path) -> None:
    if len(set(names)) != len(names):
        raise SourceFormatError(f"{where}: expected unique {what}, found duplicates")


def _read_table(path: Path, columns: list[str], **kwargs: Any) -> pd.DataFrame:
    table: pd.DataFrame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, **kwargs)
    if list(table.columns) != columns:
        raise SourceFormatError(f"{path}: expected columns {columns}, found {list(table.columns)}")
    return table


def _read_counts(path: Path, n_genes: int, n_cells: int) -> sparse.csr_matrix:
    """A genes-by-cells MatrixMarket file as a cells-by-genes matrix."""
    matrix = io.mmread(str(path))
    if matrix.shape != (n_genes, n_cells):
        raise SourceFormatError(
            f"{path}: expected shape (genes, cells) = ({n_genes}, {n_cells}), found {matrix.shape}"
        )
    return sparse.csr_matrix(sparse.coo_matrix(matrix).T)


def load_scp_ding(spec: DatasetSpec, path_of: PathOf) -> RawDataset:
    """Load the PBMC count files of Single Cell Portal study SCP424 (Ding et al. 2020).

    The study gives a UMI count matrix for the UMI-based methods and a read count matrix
    for every cell. A cell takes its UMI counts when it is in the UMI matrix and its read
    counts otherwise, so read counts are used only for the methods that have no UMIs.
    Every cell of the read matrix is returned; cells that the label table does not name
    get a null label, so the build can count and drop them.

    Built columns: `Library` (experiment and method joined by a space) and `CountSource`
    ("umi" or "read"), next to the source's `Experiment`, `Method` and `CellType`.

    Raises:
        SourceFormatError: if names repeat; a matrix disagrees with its name files; the
            two gene lists differ; the count metadata or the name map does not list the
            read matrix's cells in order; the name map is not one-to-one; a labelled cell
            has no count column or a different experiment in the two tables; the two
            tables' method names do not correspond one-to-one; or a method has cells in
            both count sources.
    """
    genes_path = path_of("umi_genes")
    genes = _plain_lines(genes_path)
    if genes != _plain_lines(path_of("read_genes")):
        raise SourceFormatError(
            f"{genes_path}: expected the same gene list as {path_of('read_genes')}"
        )
    parsed = [_DING_GENE.match(gene) for gene in genes]
    bad = [gene for gene, match in zip(genes, parsed, strict=True) if match is None]
    if bad:
        raise SourceFormatError(
            f"{genes_path}: expected gene names like ENSG..._SYMBOL, found {bad[:3]}"
        )
    gene_ids = [match.group(1) for match in parsed if match is not None]
    _unique(gene_ids, "Ensembl gene IDs", genes_path)

    umi_cells = _plain_lines(path_of("umi_cells"))
    read_cells = _plain_lines(path_of("read_cells"))
    _unique(umi_cells, "cell names", path_of("umi_cells"))
    _unique(read_cells, "cell names", path_of("read_cells"))
    position = {name: i for i, name in enumerate(read_cells)}
    outside = [name for name in umi_cells if name not in position]
    if outside:
        raise SourceFormatError(
            f"{path_of('umi_cells')}: {len(outside)} cells are not in the read matrix, "
            f"for example {outside[:3]}"
        )

    meta_path = path_of("count_metadata")
    count_meta = _read_table(meta_path, ["Name", "Experiment", "Method", "CBC"])
    map_path = path_of("name_map")
    name_map = _read_table(map_path, ["Names_TPM", "Names_Counts"])
    for path, names in ((meta_path, count_meta["Name"]), (map_path, name_map["Names_TPM"])):
        if names.tolist() != read_cells:
            raise SourceFormatError(
                f"{path}: expected the cells of {path_of('read_cells')} in the same order"
            )
    _unique(name_map["Names_Counts"].tolist(), "count-matrix names", map_path)

    labels_path = path_of("labels")
    # The second line holds Single Cell Portal's column types, not a cell.
    labels = _read_table(
        labels_path,
        ["NAME", "nGene", "nUMI", "percent.mito", "Cluster", "CellType", "Experiment", "Method"],
        skiprows=[1],
    )
    _unique(labels["NAME"].tolist(), "cell names", labels_path)
    unknown = sorted(set(labels["NAME"]) - set(read_cells))
    if unknown:
        raise SourceFormatError(
            f"{labels_path}: {len(unknown)} labelled cells have no count column, "
            f"for example {unknown[:3]}"
        )

    obs = count_meta.set_index("Name")[["Experiment", "Method"]]
    labelled = labels.set_index("NAME")
    if (obs.loc[labelled.index, "Experiment"] != labelled["Experiment"]).any():
        raise SourceFormatError(
            f"{labels_path}: Experiment differs from {meta_path} for some labelled cells"
        )
    # The two tables spell the methods differently ("(v2) A" and "V2 A").
    pairs = pd.DataFrame(
        {"labels": labelled["Method"], "counts": obs.loc[labelled.index, "Method"]}
    ).drop_duplicates()
    if pairs["labels"].duplicated().any() or pairs["counts"].duplicated().any():
        raise SourceFormatError(
            f"{labels_path}: method names do not correspond one-to-one to those of "
            f"{meta_path}: {sorted(map(tuple, pairs.to_numpy().tolist()))}"
        )

    in_umi = pd.Series(obs.index.isin(set(umi_cells)), index=obs.index)
    per_method = in_umi.groupby([obs["Experiment"], obs["Method"]]).nunique()
    if (per_method > 1).any():
        raise SourceFormatError(
            f"{path_of('umi_cells')}: methods {sorted(per_method[per_method > 1].index)} "
            "have cells both inside and outside the UMI matrix"
        )
    obs[DING_LIBRARY_COL] = obs["Experiment"] + " " + obs["Method"]
    obs[DING_COUNT_SOURCE_COL] = np.where(in_umi, "umi", "read")
    obs[spec.label_col] = labelled["CellType"].reindex(obs.index)
    obs.index.name = "barcode"
    _check_columns(spec, list(obs.columns), labels_path)

    umi = _read_counts(path_of("umi_matrix"), len(genes), len(umi_cells))
    read = _read_counts(path_of("read_matrix"), len(genes), len(read_cells))
    read_only = np.flatnonzero(~in_umi.to_numpy())
    stacked = sparse.vstack([umi, read[read_only]], format="csr")
    stacked_names = [*umi_cells, *(read_cells[i] for i in read_only)]
    row_of = {name: i for i, name in enumerate(stacked_names)}
    values = stacked[[row_of[name] for name in read_cells]]
    return RawDataset(
        values=sparse.csr_matrix(values), obs=obs[_required_columns(spec)], gene_ids=gene_ids
    )


LOADERS: dict[str, Callable[[DatasetSpec, PathOf], RawDataset]] = {
    "scib_h5ad": load_scib_h5ad,
    "scxa_mtx": load_scxa_mtx,
    "scp_ding": load_scp_ding,
}
