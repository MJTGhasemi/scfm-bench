"""The file that carries cells from the benchmark environment to a model's environment.

UCE and TranscriptFormer pin versions of numpy and anndata that exclude this repository's
own, so their environments cannot read the processed `.h5ad` files. `EmbedInput` holds what
an embedding needs and nothing else: raw counts, gene names, barcodes and each cell's
`batch` (its technology, for TranscriptFormer's assay token). It has no label field, so an
embedding step cannot see a label. This module imports numpy and scipy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class EmbedInput:
    """Cells to embed: a cells-by-genes count matrix and its row and column names."""

    dataset: str
    barcodes: list[str]
    batches: list[str]
    symbols: list[str]  # "" where a gene has none
    ensembl_ids: list[str]  # "" where a gene has none
    counts: sparse.csr_matrix

    def __post_init__(self) -> None:
        cells, genes = self.counts.shape
        if len(self.barcodes) != cells or len(self.batches) != cells:
            raise ValueError("barcodes and batches must have one entry per row of counts")
        if len(self.symbols) != genes or len(self.ensembl_ids) != genes:
            raise ValueError("symbols and ensembl_ids must have one entry per column of counts")
        if len(set(self.barcodes)) != cells:
            raise ValueError("barcodes are not unique")
        data = self.counts.data
        if data.size and (data.min() < 0 or np.any(data != np.round(data))):
            raise ValueError("counts must be non-negative integers")

    def rows(self, index: Sequence[int]) -> EmbedInput:
        """The cells at `index`, in that order."""
        idx = [int(i) for i in index]
        return EmbedInput(
            dataset=self.dataset,
            barcodes=[self.barcodes[i] for i in idx],
            batches=[self.batches[i] for i in idx],
            symbols=self.symbols,
            ensembl_ids=self.ensembl_ids,
            counts=sparse.csr_matrix(self.counts[idx]),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez(
                handle,
                dataset=np.asarray(self.dataset, dtype=str),
                barcodes=np.asarray(self.barcodes, dtype=str),
                batches=np.asarray(self.batches, dtype=str),
                symbols=np.asarray(self.symbols, dtype=str),
                ensembl_ids=np.asarray(self.ensembl_ids, dtype=str),
                data=self.counts.data.astype(np.int64),
                indices=self.counts.indices,
                indptr=self.counts.indptr,
                shape=np.asarray(self.counts.shape),
            )

    @classmethod
    def load(cls, path: Path) -> EmbedInput:
        with np.load(path, allow_pickle=False) as z:
            shape = (int(z["shape"][0]), int(z["shape"][1]))
            counts = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
            return cls(
                dataset=str(z["dataset"]),
                barcodes=z["barcodes"].tolist(),
                batches=z["batches"].tolist(),
                symbols=z["symbols"].tolist(),
                ensembl_ids=z["ensembl_ids"].tolist(),
                counts=counts,
            )
