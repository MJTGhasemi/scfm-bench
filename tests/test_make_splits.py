import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from scfm_bench.data.schema import LABEL_COL
from scfm_bench.splits.checks import (
    check_barcodes_known,
    check_groups_held_out,
    check_labels_in_train,
    check_min_train_cells,
)
from scfm_bench.splits.make_splits import make_iid_split, make_ood_split, select_groups
from scfm_bench.splits.spec import Draw, GroupSelector, IidSpec, OodSpec
from scfm_bench.splits.split import Split, SplitError

IID = IidSpec(val_fraction=0.1, test_fraction=0.2, seed=0)
MIN_TRAIN = 10


def make_obs(seed: int = 0) -> pd.DataFrame:
    """8 donors in 2 studies and 2 disease groups; type `rare` exists only in donor d7."""
    rng = np.random.default_rng(seed)
    n = 800
    donor = rng.integers(0, 8, size=n)
    obs = pd.DataFrame(
        {
            LABEL_COL: rng.choice(["a", "b", "c"], size=n, p=[0.6, 0.3, 0.1]),
            "donor": [f"d{d}" for d in donor],
            "study": [f"s{d // 4}" for d in donor],
            "disease": ["case" if d % 2 else "control" for d in donor],
        },
        index=pd.Index([f"cell{i:04d}" for i in range(n)], name="barcode"),
    )
    obs.loc[(obs["donor"] == "d7") & (obs[LABEL_COL] == "c"), LABEL_COL] = "rare"
    return obs


def ood_spec(test: list[str], val: list[str]) -> OodSpec:
    return OodSpec(
        description="x",
        test=GroupSelector(col="donor", groups=test),
        val=GroupSelector(col="donor", groups=val),
    )


def test_ood_holds_out_whole_groups_and_keeps_every_other_cell() -> None:
    obs = make_obs()
    # A minimum of 1 is the plan's rule alone; the fixture's `rare` type has few cells.
    result = make_ood_split(obs, ood_spec(["d0", "d1"], ["d2"]), min_train_cells=1)
    split = result.split
    assert set(obs.loc[list(split.test), "donor"]) == {"d0", "d1"}
    assert set(obs.loc[list(split.val), "donor"]) == {"d2"}
    assert set(obs.loc[list(split.train), "donor"]) == {"d3", "d4", "d5", "d6", "d7"}
    assert len(split.train) + len(split.val) + len(split.test) == len(obs)
    assert result.removed == {}
    check_groups_held_out(obs, split, "donor", "donor")
    check_labels_in_train(obs, split)


def test_test_cells_of_types_absent_from_train_are_removed_and_counted() -> None:
    obs = make_obs()
    n_rare = int((obs[LABEL_COL] == "rare").sum())
    assert n_rare > 0
    result = make_ood_split(obs, ood_spec(["d7"], ["d0"]), MIN_TRAIN)
    assert result.removed == {"rare": {"train": 0, "val": 0, "test": n_rare}}
    assert "rare" not in set(obs.loc[list(result.split.test), LABEL_COL])
    assert len(result.split.test) == int((obs["donor"] == "d7").sum()) - n_rare
    check_labels_in_train(obs, result.split)


def test_types_below_the_training_minimum_leave_every_side() -> None:
    """`rare` lives in d7 only; make d7 train, then move a few rare cells to val and test."""
    obs = make_obs()
    rare = obs.index[obs[LABEL_COL] == "rare"]
    obs.loc[rare[:1], "donor"] = "d0"  # test
    obs.loc[rare[1:3], "donor"] = "d1"  # val
    n_train = len(rare) - 3
    spec = ood_spec(["d0"], ["d1"])

    kept = make_ood_split(obs, spec, min_train_cells=n_train)
    assert kept.removed == {}
    assert "rare" in set(obs.loc[list(kept.split.train), LABEL_COL])

    dropped = make_ood_split(obs, spec, min_train_cells=n_train + 1)
    assert dropped.removed == {"rare": {"train": n_train, "val": 2, "test": 1}}
    assert dropped.n_removed == len(rare)
    split = dropped.split
    assert not set(rare) & {*split.train, *split.val, *split.test}
    assert len(split.train) + len(split.val) + len(split.test) + len(rare) == len(obs)
    check_min_train_cells(obs, split, n_train + 1)
    with pytest.raises(SplitError, match="fewer than"):
        check_min_train_cells(obs, kept.split, n_train + 1)


def test_test_and_val_may_use_different_columns() -> None:
    obs = make_obs()
    spec = OodSpec(
        description="x",
        test=GroupSelector(col="study", groups=["s1"]),
        val=GroupSelector(col="donor", groups=["d3"]),
    )
    split = make_ood_split(obs, spec, MIN_TRAIN).split
    assert set(obs.loc[list(split.test), "study"]) == {"s1"}
    assert set(obs.loc[list(split.train), "donor"]) == {"d0", "d1", "d2"}
    check_groups_held_out(obs, split, "study", "donor")


def test_drawn_groups_are_stratified_seeded_and_independent_of_row_order() -> None:
    obs = make_obs()
    selector = GroupSelector(col="donor", draw=Draw(fraction=0.25, stratify_col="disease", seed=0))
    chosen = select_groups(obs, selector)
    disease = obs.drop_duplicates("donor").set_index("donor")["disease"]
    assert sorted(disease[list(chosen)]) == ["case", "control"]
    assert select_groups(obs.sample(frac=1, random_state=1), selector) == chosen
    other = {
        select_groups(
            obs,
            GroupSelector(col="donor", draw=Draw(fraction=0.25, stratify_col="disease", seed=s)),
        )
        for s in range(10)
    }
    assert len(other) > 1


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (ood_spec(["nope"], ["d0"]), "not found in obs"),
        (ood_spec(["d0"], ["d0"]), "not found in obs"),  # val is chosen after test is removed
        (ood_spec([f"d{i}" for i in range(8)], ["d0"]), "leaves no group"),
        (
            OodSpec(
                description="x",
                test=GroupSelector(col="missing", groups=["d0"]),
                val=GroupSelector(col="donor", groups=["d1"]),
            ),
            "no column 'missing'",
        ),
        (
            OodSpec(
                description="x",
                test=GroupSelector(
                    col="study", draw=Draw(fraction=0.5, stratify_col="disease", seed=0)
                ),
                val=GroupSelector(col="donor", groups=["d1"]),
            ),
            "varies within groups",
        ),
    ],
)
def test_bad_ood_specs_are_rejected(spec: OodSpec, message: str) -> None:
    with pytest.raises(SplitError, match=message):
        make_ood_split(make_obs(), spec, MIN_TRAIN)


def test_selector_needs_exactly_one_of_groups_and_draw() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        GroupSelector(col="donor")
    with pytest.raises(ValidationError, match="exactly one"):
        GroupSelector(col="donor", groups=["a"], draw=Draw(fraction=0.5, seed=0))


def test_iid_is_stratified_complete_and_deterministic() -> None:
    obs = make_obs()
    built = make_iid_split(obs, IID, min_train_cells=1)
    split = built.split
    assert built.removed == {}
    assert sorted([*split.train, *split.val, *split.test]) == sorted(obs.index)
    labels = obs[LABEL_COL]
    for label, n in labels.value_counts().items():
        n_test = int((labels.loc[list(split.test)] == label).sum())
        n_val = int((labels.loc[list(split.val)] == label).sum())
        assert abs(n_test - 0.2 * n) <= 0.5
        assert abs(n_val - 0.1 * n) <= 0.5
    assert make_iid_split(obs.sample(frac=1, random_state=3), IID, 1).split == split
    assert make_iid_split(obs, IID.model_copy(update={"seed": 1}), 1).split != split
    check_labels_in_train(obs, split)


# The checks themselves must fail on a broken split, or they prove nothing.
def test_checks_catch_deliberately_broken_splits() -> None:
    obs = make_obs()
    good = make_ood_split(obs, ood_spec(["d0", "d1"], ["d2"]), MIN_TRAIN).split
    moved = good.test[0]
    leaky = Split(name="x", train=(*good.train, moved), val=good.val, test=good.test[1:])
    with pytest.raises(SplitError, match="appear on both sides"):
        check_groups_held_out(obs, leaky, "donor", "donor")

    d7_rare = tuple(obs.index[(obs["donor"] == "d7") & (obs[LABEL_COL] == "rare")])
    rest = tuple(b for b in obs.index if b not in d7_rare)
    unseen = Split(name="x", train=rest[10:], val=rest[:10], test=d7_rare)
    with pytest.raises(SplitError, match=r"test has cell types absent from train: \['rare'\]"):
        check_labels_in_train(obs, unseen)
    val_unseen = Split(name="x", train=rest[20:], val=(*rest[:10], *d7_rare), test=rest[10:20])
    with pytest.raises(SplitError, match=r"val has cell types absent from train: \['rare'\]"):
        check_labels_in_train(obs, val_unseen)

    ghost = Split(name="x", train=(*good.train, "not-a-cell"), val=good.val, test=good.test)
    with pytest.raises(SplitError, match="not in the dataset"):
        check_barcodes_known(obs, ghost)
