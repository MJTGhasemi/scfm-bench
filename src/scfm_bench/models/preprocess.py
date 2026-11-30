"""Expression preprocessing for the baselines: log1p CP10k, highly variable genes, scaling.

Everything that is estimated from data (the gene selection, the per-gene mean and standard
deviation) is estimated in `fit`, on the cells passed to `fit`. `transform` only applies it.
Library-size normalisation is per cell and needs no fitting.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from scfm_bench.data.schema import COUNTS_LAYER

Float32Array = npt.NDArray[np.float32]


def log_normalize(adata: AnnData, target_sum: float) -> sparse.csr_matrix:
    """log1p of counts scaled to `target_sum` per cell, over every gene of `adata`.

    Raises:
        ValueError: if a cell has no counts.
    """
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER], dtype=np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if (totals <= 0).any():
        raise ValueError(f"{int((totals <= 0).sum())} cells have no counts; cannot normalise")
    normalized = sparse.diags(target_sum / totals).dot(counts).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized


def select_hvgs(lognorm: sparse.csr_matrix, gene_names: list[str], n_top_genes: int) -> list[str]:
    """The `n_top_genes` most variable genes (scanpy, flavor "seurat"), in input gene order.

    Genes with no count in these cells are never selected, so fewer genes come back when
    fewer are expressed.
    """
    expressed = np.asarray(lognorm.getnnz(axis=0)).ravel() > 0
    names = np.asarray(gene_names, dtype=object)[expressed]
    holder = AnnData(X=lognorm[:, expressed])
    with warnings.catch_warnings():
        # scanpy divides by zero for genes with zero mean dispersion; those rank last.
        warnings.simplefilter("ignore", RuntimeWarning)
        table = sc.pp.highly_variable_genes(
            holder, n_top_genes=min(n_top_genes, holder.n_vars), flavor="seurat", inplace=False
        )
    if table is None:
        raise RuntimeError("scanpy returned no highly-variable-gene table")
    return [str(g) for g in names[table["highly_variable"].to_numpy(dtype=bool)]]


class ExpressionPreprocessor:
    """log1p CP10k on the top highly variable genes, optionally z-scored and clipped."""

    def __init__(
        self, n_top_genes: int, *, scale: bool, target_sum: float = 1e4, max_value: float = 10.0
    ) -> None:
        self.n_top_genes = n_top_genes
        self.scale = scale
        self.target_sum = target_sum
        self.max_value = max_value
        self.genes_: list[str] = []
        self.mean_: Float32Array | None = None
        self.std_: Float32Array | None = None

    def fit(self, adata: AnnData) -> ExpressionPreprocessor:
        """Select genes and estimate scaling statistics on the cells of `adata`."""
        lognorm = log_normalize(adata, self.target_sum)
        self.genes_ = select_hvgs(lognorm, list(adata.var_names), self.n_top_genes)
        if self.scale:
            dense = self._dense(adata, lognorm)
            self.mean_ = dense.mean(axis=0)
            std = dense.std(axis=0)
            self.std_ = np.where(std > 0, std, 1.0).astype(np.float32)
        return self

    def _dense(self, adata: AnnData, lognorm: sparse.csr_matrix) -> Float32Array:
        columns = adata.var_names.get_indexer(self.genes_)
        if (columns < 0).any():
            raise ValueError("the cells to transform lack genes selected during fit")
        return np.asarray(lognorm[:, columns].toarray(), dtype=np.float32)

    def transform(self, adata: AnnData) -> Float32Array:
        """Apply the fitted gene selection and scaling to the cells of `adata`.

        Raises:
            RuntimeError: if called before `fit`.
            ValueError: if `adata` lacks a selected gene.
        """
        if not self.genes_:
            raise RuntimeError("ExpressionPreprocessor.transform called before fit")
        dense = self._dense(adata, log_normalize(adata, self.target_sum))
        if self.mean_ is not None and self.std_ is not None:
            dense = np.clip((dense - self.mean_) / self.std_, -self.max_value, self.max_value)
        return dense
