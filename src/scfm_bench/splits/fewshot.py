"""Nested few-shot training subsets: k labelled cells per class, per seed.

For each seed and class the training cells get a random order (`rank`). The k-shot
subset is the cells with `rank < k`, so the k=5 set is inside the k=10 set by
construction. A class with fewer than k training cells contributes all of them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

FEWSHOT_COLUMNS = ("seed", "cell_type", "rank", "barcode")


def draw_fewshot_ranks(train_labels: pd.Series, max_k: int, seeds: Sequence[int]) -> pd.DataFrame:
    """Rank up to `max_k` training cells per class for each seed.

    Args:
        train_labels: cell type per training cell, indexed by barcode.
        max_k: the largest k that will be requested.

    Returns:
        Columns seed, cell_type, rank, barcode; ranks run 0..min(max_k, class size)-1.
        Independent of the row order of `train_labels`.
    """
    labels = train_labels.astype(str)
    rows: list[tuple[int, str, int, str]] = []
    for seed in seeds:
        for i, label in enumerate(sorted(labels.unique())):
            barcodes = sorted(labels.index[labels == label])
            order = np.random.default_rng([seed, i]).permutation(len(barcodes))[:max_k]
            rows += [(seed, label, rank, barcodes[j]) for rank, j in enumerate(order)]
    return pd.DataFrame(rows, columns=list(FEWSHOT_COLUMNS))


def fewshot_barcodes(ranks: pd.DataFrame, k: int, seed: int) -> tuple[str, ...]:
    """Barcodes of the k-shot training subset for `seed`, sorted.

    Raises:
        ValueError: if `seed` was not drawn.
    """
    of_seed = ranks[ranks["seed"] == seed]
    if of_seed.empty:
        raise ValueError(f"no few-shot draw for seed {seed}; drawn: {sorted(set(ranks['seed']))}")
    return tuple(sorted(of_seed.loc[of_seed["rank"] < k, "barcode"].astype(str)))


def fewshot_shortfalls(train_labels: pd.Series, ks: Sequence[int]) -> pd.DataFrame:
    """Classes with fewer than max(ks) training cells and the cells used at each k.

    Returns:
        Index: cell type. Columns: `train cells`, then one `k=<k>` column per k holding
        min(k, train cells). Empty when no class is short.
    """
    counts = train_labels.astype(str).value_counts().sort_index()
    short = counts[counts < max(ks)]
    table = pd.DataFrame({"train cells": short})
    for k in ks:
        table[f"k={k}"] = short.clip(upper=k)
    table.index.name = "cell_type"
    return table
