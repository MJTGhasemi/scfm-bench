"""Rank-value encoding of cells, as Geneformer's tokenizer computes it. Pure.

For each cell (geneformer/tokenizer.py, `tokenize_anndata` and `create_dataset`):
counts / n_counts * 10,000 / the gene's nonzero median over the pretraining corpus; genes
with a zero value are left out; the rest are ordered by that value, highest first, with
`np.argsort` on the negated values (so equal values keep the order the official code gives
them); the list is cut to `max_len - 2` genes, then `<cls>` is put first and `<eos>` last.

The per-cell factor (10,000 / n_counts) does not change the order. Only the counts and the
medians do. Counts that were rounded from estimates (D1 CEL-seq and CEL-seq2, Fluidigm C1,
D3) enter as the rounded integers: rounding can create or break ties and can move a gene
across zero, which removes it from the cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

TARGET_SUM = 10_000


@dataclass(frozen=True)
class RankSettings:
    cls_id: int
    eos_id: int
    max_len: int  # model input size, special tokens included


def rank_value_tokens(
    counts: sparse.csr_matrix,
    n_counts: npt.NDArray[np.float64],
    token_ids: npt.NDArray[np.int64],
    medians: npt.NDArray[np.float64],
    settings: RankSettings,
) -> list[npt.NDArray[np.int64]]:
    """Token ids of each cell (rows of `counts`, columns in the official gene order).

    Raises:
        ValueError: if shapes disagree, a cell has no total count, or a cell has no
            expressed vocabulary gene (the official tokenizer drops such cells; here every
            cell needs a prediction, so it is an error).
    """
    n_cells, n_genes = counts.shape
    if token_ids.shape != (n_genes,) or medians.shape != (n_genes,):
        raise ValueError("one token id and one median per column expected")
    if n_counts.shape != (n_cells,):
        raise ValueError("one total count per cell expected")
    if (n_counts <= 0).any():
        raise ValueError("every cell needs a positive total count")
    csr = sparse.csr_matrix(counts, dtype=np.float64)
    csr.sort_indices()
    keep = settings.max_len - 2
    out: list[npt.NDArray[np.int64]] = []
    for i in range(n_cells):
        start, end = csr.indptr[i], csr.indptr[i + 1]
        cols = csr.indices[start:end]
        # The official order of operations, so that equal values stay equal.
        values = csr.data[start:end] / n_counts[i] * TARGET_SUM / medians[cols]
        nonzero = values != 0
        cols, values = cols[nonzero], values[nonzero]
        if cols.size == 0:
            raise ValueError(f"cell {i} has no expressed gene in the Geneformer vocabulary")
        ranked = token_ids[cols][np.argsort(-values)][:keep]
        out.append(np.concatenate([[settings.cls_id], ranked, [settings.eos_id]]).astype(np.int64))
    return out


def lengths(tokens: Sequence[npt.NDArray[np.int64]]) -> npt.NDArray[np.int64]:
    return np.asarray([len(t) for t in tokens], dtype=np.int64)
