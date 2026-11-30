import pytest

from scfm_bench.splits.split import Split, SplitError


def test_valid_split_constructs() -> None:
    split = Split(name="s", train=("a", "b"), val=("c",), test=("d",))
    assert split.test == ("d",)


@pytest.mark.parametrize(
    ("train", "val", "test", "message"),
    [
        (("a", "b"), ("b",), ("c",), "both train and val"),
        (("a", "b"), ("c",), ("a",), "both train and test"),
        (("a",), ("b", "c"), ("c",), "both val and test"),
        (("a", "a"), ("b",), ("c",), "train repeats a barcode"),
        (("a",), (), ("c",), "val is empty"),
    ],
)
def test_leaky_or_empty_split_is_rejected(
    train: tuple[str, ...], val: tuple[str, ...], test: tuple[str, ...], message: str
) -> None:
    with pytest.raises(SplitError, match=message):
        Split(name="s", train=train, val=val, test=test)


def test_hash_ignores_order_within_a_side_but_not_membership() -> None:
    base = Split(name="s", train=("a", "b"), val=("c",), test=("d",))
    reordered = Split(name="s", train=("b", "a"), val=("c",), test=("d",))
    swapped = Split(name="s", train=("a", "b"), val=("d",), test=("c",))
    assert base.sha256() == reordered.sha256()
    assert base.sha256() != swapped.sha256()
