"""Cell filters from the plan: drop rare cell types, cap the number of cells."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd


def rare_type_mask(
    labels: pd.Series, min_cells: int
) -> tuple[npt.NDArray[np.bool_], dict[str, int]]:
    """Find cells whose cell type has at least `min_cells` cells.

    Returns:
        (mask of cells to keep, dropped cell type -> its cell count).
    """
    sizes = labels.astype(str).value_counts()
    rare = sizes[sizes < min_cells]
    keep = ~labels.astype(str).isin(rare.index).to_numpy()
    return keep, {str(name): int(size) for name, size in sorted(rare.items())}


def stratified_subsample(strata: pd.Series, max_cells: int, seed: int) -> npt.NDArray[np.intp]:
    """Pick at most `max_cells` rows, keeping each stratum's share of the data.

    Stratum quotas are proportional to stratum size (largest-remainder rounding), and
    every stratum keeps at least one cell.

    Args:
        strata: one stratum key per cell (for example cell type and donor joined).
        max_cells: the cap. With no more rows than this, every row is returned.
        seed: seed of the random choice inside each stratum.

    Returns:
        Sorted row positions of the selected cells.

    Raises:
        ValueError: if there are more strata than `max_cells`.
    """
    n = len(strata)
    if n <= max_cells:
        return np.arange(n, dtype=np.intp)
    keys = strata.astype(str).to_numpy()
    names, sizes = np.unique(keys, return_counts=True)
    if len(names) > max_cells:
        raise ValueError(
            f"cannot keep one cell per stratum: {len(names)} strata but max_cells={max_cells}"
        )
    exact = sizes * (max_cells / n)
    quota = np.maximum(np.floor(exact).astype(np.int64), 1)
    remainder = exact - np.floor(exact)
    # Hand out what is left by largest remainder; take back from the largest quotas if
    # the one-cell minimum overshot the cap.
    for position in np.argsort(-remainder, kind="stable"):
        if quota.sum() >= max_cells:
            break
        if quota[position] < sizes[position]:
            quota[position] += 1
    while quota.sum() > max_cells:
        quota[int(np.argmax(quota))] -= 1

    rng = np.random.default_rng(seed)
    chosen = [
        rng.choice(np.flatnonzero(keys == name), size=int(size), replace=False)
        for name, size in zip(names, quota, strict=True)
    ]
    return np.sort(np.concatenate(chosen)).astype(np.intp)
