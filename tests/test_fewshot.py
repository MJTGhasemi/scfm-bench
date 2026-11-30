import pandas as pd
import pytest

from scfm_bench.splits.checks import check_fewshot
from scfm_bench.splits.fewshot import draw_fewshot_ranks, fewshot_barcodes, fewshot_shortfalls
from scfm_bench.splits.split import SplitError

KS = [5, 10, 25, 50, 100]
SEEDS = [0, 1, 2, 3, 4]


def train_labels() -> pd.Series:
    """Class sizes 300, 60, 7 and 2, so three classes fall short of some k."""
    sizes = {"big": 300, "mid": 60, "small": 7, "tiny": 2}
    labels = [label for label, n in sizes.items() for _ in range(n)]
    return pd.Series(labels, index=[f"cell{i:04d}" for i in range(len(labels))])


def test_subsets_are_nested_and_take_min_of_k_and_class_size() -> None:
    labels = train_labels()
    ranks = draw_fewshot_ranks(labels, max(KS), SEEDS)
    check_fewshot(ranks, labels, max(KS))
    sizes = labels.value_counts()
    for seed in SEEDS:
        previous: set[str] = set()
        for k in KS:
            subset = fewshot_barcodes(ranks, k, seed)
            assert len(set(subset)) == len(subset)
            assert previous < set(subset)
            counts = labels.loc[list(subset)].value_counts()
            assert counts.to_dict() == {label: min(k, int(n)) for label, n in sizes.items()}
            previous = set(subset)


def test_draw_is_deterministic_ignores_row_order_and_varies_with_seed() -> None:
    labels = train_labels()
    ranks = draw_fewshot_ranks(labels, 100, SEEDS)
    pd.testing.assert_frame_equal(ranks, draw_fewshot_ranks(labels.sample(frac=1), 100, SEEDS))
    assert fewshot_barcodes(ranks, 10, 0) != fewshot_barcodes(ranks, 10, 1)
    with pytest.raises(ValueError, match="no few-shot draw for seed 9"):
        fewshot_barcodes(ranks, 10, 9)


def test_shortfalls_record_classes_below_k() -> None:
    table = fewshot_shortfalls(train_labels(), KS)
    assert table.index.tolist() == ["mid", "small", "tiny"]
    assert table.loc["mid"].tolist() == [60, 5, 10, 25, 50, 60]
    assert table.loc["small"].tolist() == [7, 5, 7, 7, 7, 7]
    assert table.loc["tiny"].tolist() == [2, 2, 2, 2, 2, 2]
    assert fewshot_shortfalls(train_labels(), [1, 2]).empty


def test_check_catches_broken_draws() -> None:
    labels = train_labels()
    ranks = draw_fewshot_ranks(labels, 100, [0])
    with pytest.raises(SplitError, match="outside the training side"):
        check_fewshot(ranks, labels.iloc[1:], 100)
    with pytest.raises(SplitError, match="expected ranks"):
        check_fewshot(ranks[ranks["rank"] != 3], labels, 100)
    relabelled = ranks.assign(cell_type=ranks["cell_type"].replace({"tiny": "big"}))
    with pytest.raises(SplitError, match="label that differs"):
        check_fewshot(relabelled, labels, 100)
    with pytest.raises(SplitError, match="does not cover every training class"):
        check_fewshot(ranks[ranks["cell_type"] != "tiny"], labels, 100)
