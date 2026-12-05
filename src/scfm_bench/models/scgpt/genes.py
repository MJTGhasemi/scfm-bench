"""Map a dataset's genes to scGPT vocabulary tokens. Pure: numpy, pandas and scipy only.

Each gene is matched through the identifier its source used (`var_names`, Stage 1):
a gene symbol is looked up in the vocabulary directly, as the scGPT tutorials do; an
Ensembl ID is first translated to the CELLxGENE feature name through scGPT's
`gene_info.csv` (the conversion table its README links), because the vocabulary was built
from those feature names. Genes that end up on the same token have their counts summed
per cell (a per-cell sum, nothing is estimated from data). Unmatched genes are dropped.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from scfm_bench.data.schema import COUNTS_LAYER

GeneRoute = Literal["symbol", "ensembl"]
ENSEMBL_COL = "ensembl_id"
SYMBOL_COL = "gene_symbol"


def read_vocab(path: Path) -> dict[str, int]:
    """The checkpoint's `vocab.json`: token to id.

    Raises:
        ValueError: if the file is not a JSON object of string to integer.
    """
    loaded = json.loads(path.read_text())
    if not isinstance(loaded, dict) or not all(
        isinstance(k, str) and isinstance(v, int) for k, v in loaded.items()
    ):
        raise ValueError(f"{path}: expected a JSON object mapping gene symbols to integer ids")
    return dict(loaded)


def read_gene_info(path: Path) -> dict[str, str]:
    """scGPT's `gene_info.csv`: Ensembl ID (`feature_id`) to feature name.

    Raises:
        ValueError: if a column is missing or an Ensembl ID is listed twice.
    """
    table = pd.read_csv(path)
    for col in ("feature_id", "feature_name"):
        if col not in table.columns:
            raise ValueError(f"{path} lacks column {col!r}; found {list(table.columns)}")
    if table["feature_id"].duplicated().any():
        raise ValueError(f"{path}: an Ensembl ID appears more than once")
    return dict(
        zip(table["feature_id"].astype(str), table["feature_name"].astype(str), strict=True)
    )


def gene_route(adata: AnnData) -> GeneRoute:
    """ "ensembl" when `var_names` are the Ensembl IDs (the source used them), else "symbol"."""
    return "ensembl" if bool((adata.var_names == adata.var[ENSEMBL_COL]).all()) else "symbol"


def gene_tokens(
    adata: AnnData, vocab: Mapping[str, int], gene_info: Mapping[str, str]
) -> list[str | None]:
    """The vocabulary token of each gene of `adata`, or None when it has none."""
    if gene_route(adata) == "ensembl":
        names: Sequence[str | None] = [gene_info.get(str(g)) for g in adata.var_names]
    else:
        names = [str(g) for g in adata.var_names]
    return [n if n is not None and n in vocab else None for n in names]


@dataclass(frozen=True)
class CollapsedCounts:
    """Counts with one column per vocabulary token, in order of first appearance."""

    counts: sparse.csr_matrix
    tokens: list[str]


def collapse_counts(adata: AnnData, tokens: Sequence[str | None]) -> CollapsedCounts:
    """Sum the raw counts of genes that share a token; drop genes without one.

    Raises:
        ValueError: if `tokens` does not have one entry per gene, or no gene has a token.
    """
    if len(tokens) != adata.n_vars:
        raise ValueError(f"expected {adata.n_vars} tokens, found {len(tokens)}")
    order: dict[str, int] = {}
    rows, cols = [], []
    for j, token in enumerate(tokens):
        if token is None:
            continue
        rows.append(j)
        cols.append(order.setdefault(token, len(order)))
    if not order:
        raise ValueError("no gene of this dataset is in the scGPT vocabulary")
    # Gene-to-token indicator matrix; counts @ indicator sums genes that share a token.
    indicator = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(adata.n_vars, len(order))
    )
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER], dtype=np.float32) @ indicator
    return CollapsedCounts(sparse.csr_matrix(counts), list(order))


def coverage_report(adata: AnnData, tokens: Sequence[str | None]) -> dict[str, str | float | int]:
    """How much of `adata` the vocabulary covers, over genes and over raw counts."""
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER])
    per_gene = np.asarray(counts.sum(axis=0)).ravel()
    matched = np.array([t is not None for t in tokens])
    token_series = pd.Series([t for t in tokens if t is not None], dtype=object)
    shared = token_series.duplicated(keep=False).to_numpy()
    matched_idx = np.flatnonzero(matched)
    total = float(per_gene.sum())
    return {
        "route": gene_route(adata),
        "n_genes": int(adata.n_vars),
        "n_matched": int(matched.sum()),
        "share_genes_matched": float(matched.mean()),
        "share_counts_matched": float(per_gene[matched].sum() / total) if total else 0.0,
        "n_tokens": int(token_series.nunique()),
        "n_genes_sharing_a_token": int(shared.sum()),
        "share_counts_on_shared_tokens": float(per_gene[matched_idx[shared]].sum() / total)
        if total
        else 0.0,
    }
