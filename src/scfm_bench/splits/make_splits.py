"""Build iid and out-of-distribution splits from an `obs` table. Pure functions, no I/O.

Results do not depend on the row order of `obs`: barcodes and groups are sorted before
any random draw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scfm_bench.data.schema import LABEL_COL
from scfm_bench.splits.spec import GroupSelector, IidSpec, OodSpec, ShiftSplitSpec
from scfm_bench.splits.split import Split, SplitError

SIDES = ("train", "val", "test")


@dataclass(frozen=True)
class BuiltSplit:
    """A split plus the cells the label-set rule removed from it."""

    split: Split
    # Cell type -> side -> cells removed because the type has too few training cells.
    removed: dict[str, dict[str, int]]

    @property
    def n_removed(self) -> int:
        return sum(sum(by_side.values()) for by_side in self.removed.values())


@dataclass(frozen=True)
class OodResult(BuiltSplit):
    """An OOD split plus the groups that were held out."""

    test_groups: tuple[str, ...]
    val_groups: tuple[str, ...]


@dataclass(frozen=True)
class ShiftResult(BuiltSplit):
    """A split whose test side is made of named groups; the groups partition `split.test`."""

    # Test group name -> its barcodes, sorted.
    test_groups: dict[str, tuple[str, ...]]


def restrict_label_set(
    labels: pd.Series, name: str, sides: dict[str, pd.Series], min_train_cells: int
) -> BuiltSplit:
    """Keep only cell types with at least `min_train_cells` training cells, on every side.

    This covers the plan's rule (test labels are a subset of train labels) and the
    stricter rule of docs/DECISIONS.md: a type the models cannot learn from is not part
    of the split's label set, so it is removed from train, val and test and counted.

    Args:
        labels: cell type per cell, indexed by barcode.
        sides: boolean mask per side ("train", "val", "test"), aligned with `labels`.

    Raises:
        SplitError: if a side ends up empty.
    """
    train_counts = labels[sides["train"]].value_counts()
    kept = set(train_counts.index[train_counts >= min_train_cells])
    dropped = ~labels.isin(kept)
    removed: dict[str, dict[str, int]] = {}
    for label in sorted(labels[dropped].unique()):
        of_label = labels == label
        removed[str(label)] = {side: int((of_label & sides[side]).sum()) for side in SIDES}
    barcodes = {side: tuple(sorted(labels.index[sides[side] & ~dropped])) for side in SIDES}
    split = Split(name=name, train=barcodes["train"], val=barcodes["val"], test=barcodes["test"])
    return BuiltSplit(split=split, removed=removed)


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _column(obs: pd.DataFrame, col: str) -> pd.Series:
    if col not in obs.columns:
        raise SplitError(f"obs has no column {col!r}; found {list(obs.columns)}")
    return obs[col].astype(str)


def select_groups(obs: pd.DataFrame, selector: GroupSelector) -> tuple[str, ...]:
    """Resolve a selector to group names present in `obs`.

    Raises:
        SplitError: if a named group is absent, a stratum column varies within a group,
            or the selection would take every group.
    """
    values = _column(obs, selector.col)
    present = sorted(values.unique())
    if selector.groups is not None:
        missing = sorted(set(selector.groups) - set(present))
        if missing:
            raise SplitError(
                f"groups {missing} not found in obs[{selector.col!r}]; present: {present}"
            )
        chosen = sorted(selector.groups)
    else:
        draw = selector.draw
        assert draw is not None  # guaranteed by GroupSelector validation
        strata: dict[str, list[str]] = {"": present}
        if draw.stratify_col is not None:
            pairs = pd.DataFrame({"group": values, "stratum": _column(obs, draw.stratify_col)})
            per_group = pairs.groupby("group")["stratum"].nunique()
            mixed = sorted(per_group[per_group > 1].index)
            if mixed:
                raise SplitError(
                    f"obs[{draw.stratify_col!r}] varies within groups {mixed}; "
                    "a stratum must be constant per group"
                )
            first = pairs.drop_duplicates("group").set_index("group")["stratum"]
            strata = {}
            for group in present:
                strata.setdefault(str(first[group]), []).append(group)
        rng = np.random.default_rng(draw.seed)
        chosen = []
        for stratum in sorted(strata):
            groups = strata[stratum]
            n = max(1, _round_half_up(draw.fraction * len(groups)))
            chosen += [str(g) for g in rng.choice(groups, size=min(n, len(groups)), replace=False)]
        chosen = sorted(chosen)
    if len(chosen) >= len(present):
        raise SplitError(
            f"selecting {chosen} from obs[{selector.col!r}] leaves no group for the other sides"
        )
    return tuple(chosen)


def make_ood_split(
    obs: pd.DataFrame, spec: OodSpec, min_train_cells: int, name: str = "ood"
) -> OodResult:
    """Hold out whole groups for test, then whole groups of the rest for validation.

    Cell types with fewer than `min_train_cells` training cells are removed from every
    side and counted (see `restrict_label_set`). Nothing else is dropped.

    Args:
        obs: one row per cell, indexed by barcode, with `cell_type` and the spec's columns.

    Raises:
        SplitError: if a group is missing, a side ends up empty, or sides overlap.
    """
    labels = _column(obs, LABEL_COL)
    test_groups = select_groups(obs, spec.test)
    in_test = _column(obs, spec.test.col).isin(test_groups)
    rest = obs[~in_test]
    val_groups = select_groups(rest, spec.val)
    in_val = ~in_test & _column(obs, spec.val.col).isin(val_groups)
    in_train = ~in_test & ~in_val

    built = restrict_label_set(
        labels, name, {"train": in_train, "val": in_val, "test": in_test}, min_train_cells
    )
    return OodResult(
        split=built.split, removed=built.removed, test_groups=test_groups, val_groups=val_groups
    )


def make_iid_split(
    obs: pd.DataFrame, spec: IidSpec, min_train_cells: int, name: str = "iid"
) -> BuiltSplit:
    """Random split stratified by cell type, over every cell of `obs`.

    Per class, test takes `test_fraction` and val `val_fraction` of the cells (rounded
    half up) and train takes the rest. Cell types left with fewer than `min_train_cells`
    training cells are then removed from every side and counted.

    Raises:
        SplitError: if a side ends up empty.
    """
    labels = _column(obs, LABEL_COL)
    sides: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for i, label in enumerate(sorted(labels.unique())):
        barcodes = np.array(sorted(labels.index[labels == label]), dtype=object)
        shuffled = barcodes[np.random.default_rng([spec.seed, i]).permutation(len(barcodes))]
        n_test = _round_half_up(spec.test_fraction * len(barcodes))
        n_val = _round_half_up(spec.val_fraction * len(barcodes))
        sides["test"] += shuffled[:n_test].tolist()
        sides["val"] += shuffled[n_test : n_test + n_val].tolist()
        sides["train"] += shuffled[n_test + n_val :].tolist()
    masks = {side: pd.Series(labels.index.isin(sides[side]), index=labels.index) for side in SIDES}
    return restrict_label_set(labels, name, masks, min_train_cells)


def make_shift_split(obs: pd.DataFrame, spec: ShiftSplitSpec, min_train_cells: int) -> ShiftResult:
    """Put whole values of `spec.col` on train, validation and the named test groups.

    Cell types with fewer than `min_train_cells` training cells are removed from every
    side and counted (see `restrict_label_set`). Nothing else is dropped.

    Raises:
        SplitError: if a named value is absent from the data, a value present in the data
            is given to no side, or a side or test group ends up empty.
    """
    labels = _column(obs, LABEL_COL)
    values = _column(obs, spec.col)
    present = set(values.unique())
    named = {*spec.train, *spec.val, *(v for group in spec.test.values() for v in group)}
    missing = sorted(named - present)
    if missing:
        raise SplitError(
            f"split {spec.name!r}: values {missing} not found in obs[{spec.col!r}]; "
            f"present: {sorted(present)}"
        )
    unassigned = sorted(present - named)
    if unassigned:
        raise SplitError(
            f"split {spec.name!r}: values {unassigned} of obs[{spec.col!r}] are on no side"
        )
    in_group: dict[str, pd.Series] = {name: values.isin(group) for name, group in spec.test.items()}
    in_test = pd.Series(False, index=obs.index)
    for mask in in_group.values():
        in_test = in_test | mask
    sides: dict[str, pd.Series] = {
        "train": values.isin(spec.train),
        "val": values.isin(spec.val),
        "test": in_test,
    }
    built = restrict_label_set(labels, spec.name, sides, min_train_cells)
    kept_test = set(built.split.test)
    test_groups = {
        name: tuple(sorted(b for b in obs.index[mask] if b in kept_test))
        for name, mask in in_group.items()
    }
    empty = sorted(name for name, barcodes in test_groups.items() if not barcodes)
    if empty:
        raise SplitError(f"split {spec.name!r}: test groups {empty} are empty")
    return ShiftResult(split=built.split, removed=built.removed, test_groups=test_groups)
