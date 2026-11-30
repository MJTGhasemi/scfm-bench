import numpy as np
import pandas as pd
import pytest

from scfm_bench.data.filters import rare_type_mask, stratified_subsample


def test_rare_types_are_dropped_and_counted() -> None:
    labels = pd.Series(["a"] * 5 + ["b"] * 2 + ["c"] * 3)
    keep, dropped = rare_type_mask(labels, min_cells=3)
    assert keep.tolist() == [True] * 5 + [False] * 2 + [True] * 3
    assert dropped == {"b": 2}


def test_threshold_is_inclusive() -> None:
    keep, dropped = rare_type_mask(pd.Series(["a"] * 3), min_cells=3)
    assert keep.all()
    assert dropped == {}


def test_subsample_returns_everything_under_the_cap() -> None:
    strata = pd.Series(["a", "b", "a"])
    assert stratified_subsample(strata, max_cells=3, seed=0).tolist() == [0, 1, 2]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("max_cells", [10, 137, 500])
def test_subsample_invariants(seed: int, max_cells: int) -> None:
    rng = np.random.default_rng(seed)
    strata = pd.Series(rng.choice(["a", "b", "c", "d"], size=1000, p=[0.6, 0.3, 0.09, 0.01]))
    chosen = stratified_subsample(strata, max_cells, seed)

    assert len(chosen) == max_cells
    assert len(set(chosen.tolist())) == max_cells
    assert chosen.tolist() == sorted(chosen.tolist())
    assert chosen.min() >= 0
    assert chosen.max() < len(strata)
    before = strata.value_counts()
    after = strata.iloc[chosen].value_counts()
    # Every stratum survives and stays within one cell of its proportional share,
    # apart from the one-cell minimum.
    for name, size in before.items():
        exact = size * max_cells / len(strata)
        assert after[name] >= 1
        assert abs(after[name] - max(exact, 1)) <= 1.0 + 1e-9


def test_subsample_is_deterministic_and_seed_dependent() -> None:
    strata = pd.Series(["a", "b"] * 500)
    first = stratified_subsample(strata, 100, seed=0)
    assert first.tolist() == stratified_subsample(strata, 100, seed=0).tolist()
    assert first.tolist() != stratified_subsample(strata, 100, seed=1).tolist()


def test_more_strata_than_cells_fails() -> None:
    strata = pd.Series([f"s{i}" for i in range(10)])
    with pytest.raises(ValueError, match="10 strata"):
        stratified_subsample(strata, max_cells=5, seed=0)
