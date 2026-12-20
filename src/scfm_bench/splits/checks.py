"""Leakage rules of plan section 4, as checks that raise. Used by tests and by the build."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from scfm_bench.data.schema import LABEL_COL
from scfm_bench.splits.split import Split, SplitError


def check_barcodes_known(obs: pd.DataFrame, split: Split) -> None:
    """Every barcode of the split must be a cell of the dataset.

    Raises:
        SplitError: naming the side and examples of unknown barcodes.
    """
    known = set(obs.index)
    for side, barcodes in (("train", split.train), ("val", split.val), ("test", split.test)):
        unknown = sorted(set(barcodes) - known)
        if unknown:
            raise SplitError(
                f"split {split.name!r}: {len(unknown)} {side} barcodes are not in the dataset, "
                f"for example {unknown[:3]}"
            )


def check_labels_in_train(obs: pd.DataFrame, split: Split) -> None:
    """The label sets of test and val must be subsets of the label set of train.

    Raises:
        SplitError: naming the cell types that a side has and train lacks.
    """
    labels = obs[LABEL_COL].astype(str)
    train = set(labels.loc[list(split.train)])
    for side, barcodes in (("test", split.test), ("val", split.val)):
        unseen = sorted(set(labels.loc[list(barcodes)]) - train)
        if unseen:
            raise SplitError(
                f"split {split.name!r}: {side} has cell types absent from train: {unseen}"
            )


def check_min_train_cells(obs: pd.DataFrame, split: Split, min_train_cells: int) -> None:
    """Every cell type of train must have at least `min_train_cells` training cells.

    Raises:
        SplitError: naming the cell types below the minimum and their counts.
    """
    counts = obs.loc[list(split.train), LABEL_COL].astype(str).value_counts()
    low = counts[counts < min_train_cells].sort_index().to_dict()
    if low:
        raise SplitError(
            f"split {split.name!r}: cell types with fewer than {min_train_cells} training "
            f"cells: {low}"
        )


def check_groups_held_out(obs: pd.DataFrame, split: Split, test_col: str, val_col: str) -> None:
    """No held-out group may appear on both sides.

    A value of `test_col` found in test must not occur in train or val, and a value of
    `val_col` found in val must not occur in train or test.

    Raises:
        SplitError: naming the groups that appear on both sides.
    """

    def groups(col: str, barcodes: Sequence[str]) -> set[str]:
        return set(obs.loc[list(barcodes), col].astype(str))

    for col, held, others in (
        (test_col, split.test, (*split.train, *split.val)),
        (val_col, split.val, (*split.train, *split.test)),
    ):
        shared = sorted(groups(col, held) & groups(col, others))
        if shared:
            raise SplitError(
                f"split {split.name!r}: groups {shared} of obs[{col!r}] appear on both sides"
            )


def check_test_groups(
    obs: pd.DataFrame, split: Split, test_groups: Mapping[str, Sequence[str]], col: str
) -> None:
    """Named test groups must partition the test side and share no value of `col`.

    With `check_groups_held_out` on the same column, this gives: no value of `col` (a
    donor, a library) is on two sides, and no test group shares a cell or a value of
    `col` with training, validation or another test group.

    Raises:
        SplitError: naming the cells or values that break the rule.
    """
    seen: dict[str, str] = {}
    values_of: dict[str, set[str]] = {}
    for name, barcodes in test_groups.items():
        if not barcodes:
            raise SplitError(f"split {split.name!r}: test group {name!r} is empty")
        for barcode in barcodes:
            if barcode in seen:
                raise SplitError(
                    f"split {split.name!r}: cell {barcode!r} is in test groups "
                    f"{seen[barcode]!r} and {name!r}"
                )
            seen[barcode] = name
        values_of[name] = set(obs.loc[list(barcodes), col].astype(str))
    if set(seen) != set(split.test):
        outside = sorted(set(seen) - set(split.test))
        ungrouped = sorted(set(split.test) - set(seen))
        raise SplitError(
            f"split {split.name!r}: test groups must cover the test side exactly; "
            f"{len(outside)} grouped cells are not test cells (for example {outside[:3]}) and "
            f"{len(ungrouped)} test cells are in no group (for example {ungrouped[:3]})"
        )
    names = sorted(values_of)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = sorted(values_of[first] & values_of[second])
            if shared:
                raise SplitError(
                    f"split {split.name!r}: values {shared} of obs[{col!r}] are in test groups "
                    f"{first!r} and {second!r}"
                )


def check_fewshot(ranks: pd.DataFrame, train_labels: pd.Series, max_k: int) -> None:
    """Few-shot draws must come from train, carry the right label, and be nested.

    Nesting holds when, per seed and class, ranks are exactly 0..n-1 with
    n = min(max_k, class size in train) and no barcode repeats.

    Raises:
        SplitError: on the first violation found.
    """
    labels = train_labels.astype(str)
    outside = sorted(set(ranks["barcode"]) - set(labels.index))
    if outside:
        raise SplitError(f"few-shot cells outside the training side, for example {outside[:3]}")
    wrong = ranks[labels.loc[ranks["barcode"]].to_numpy() != ranks["cell_type"].to_numpy()]
    if len(wrong):
        raise SplitError(f"{len(wrong)} few-shot rows carry a label that differs from the data")
    sizes = labels.value_counts()
    for seed, of_seed in ranks.groupby("seed"):
        if of_seed["barcode"].duplicated().any():
            raise SplitError(f"few-shot seed {seed} repeats a barcode")
        if set(of_seed["cell_type"]) != set(sizes.index):
            raise SplitError(f"few-shot seed {seed} does not cover every training class")
        for label, of_class in of_seed.groupby("cell_type"):
            expected = min(max_k, int(sizes[str(label)]))
            if sorted(of_class["rank"]) != list(range(expected)):
                raise SplitError(
                    f"few-shot seed {seed}, class {label!r}: expected ranks 0..{expected - 1}, "
                    f"found {len(of_class)} rows"
                )
