"""Stage 2 acceptance checks on the frozen split files of the real datasets.

Excluded from the default test run and from CI (they need `data/processed/`);
`make splits` runs them after the build.
"""

from pathlib import Path

import anndata as ad
import pandas as pd
import pytest

from scfm_bench.data.manifest import read_manifest
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.splits.build import plan_dataset, plan_files, plan_shift, shift_files
from scfm_bench.splits.checks import (
    check_barcodes_known,
    check_fewshot,
    check_groups_held_out,
    check_labels_in_train,
    check_min_train_cells,
    check_test_groups,
)
from scfm_bench.splits.fewshot import fewshot_barcodes
from scfm_bench.splits.files import (
    SplitMeta,
    read_fewshot_ranks,
    read_meta,
    read_split,
    read_test_groups,
)
from scfm_bench.splits.report import render_report, render_shift
from scfm_bench.splits.spec import ShiftSplitSpec, load_splits_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_splits_config(REPO_ROOT / "configs" / "splits.yaml")
NAMES = [dataset.name for dataset in CONFIG.datasets]

pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module", params=NAMES)
def frozen(request: pytest.FixtureRequest) -> tuple[str, pd.DataFrame, Path, SplitMeta]:
    name = request.param
    backed = ad.read_h5ad(REPO_ROOT / CONFIG.processed_dir / f"{name}.h5ad", backed="r")
    obs = backed.obs.copy()
    backed.file.close()
    directory = REPO_ROOT / CONFIG.splits_dir / name
    return name, obs, directory, read_meta(directory)


@pytest.mark.parametrize("split_name", ["iid", "ood"])
def test_no_barcode_on_two_sides_and_test_labels_in_train(
    frozen: tuple[str, pd.DataFrame, Path, SplitMeta], split_name: str
) -> None:
    _, obs, directory, _ = frozen
    split = read_split(directory, split_name)  # Split rejects repeated or shared barcodes
    assert not set(split.train) & set(split.val)
    assert not set(split.train) & set(split.test)
    assert not set(split.val) & set(split.test)
    check_barcodes_known(obs, split)
    check_labels_in_train(obs, split)
    check_min_train_cells(obs, split, CONFIG.min_train_cells_per_class)


@pytest.mark.parametrize("split_name", ["iid", "ood"])
def test_every_cell_is_on_one_side_or_counted_as_removed(
    frozen: tuple[str, pd.DataFrame, Path, SplitMeta], split_name: str
) -> None:
    _, obs, directory, meta = frozen
    split = read_split(directory, split_name)
    record = meta.iid if split_name == "iid" else meta.ood
    assert record is not None
    kept = {*split.train, *split.val, *split.test}
    left_out = obs.loc[~obs.index.isin(kept), LABEL_COL].astype(str)
    removed = {label: sum(by_side.values()) for label, by_side in record.removed.items()}
    assert left_out.value_counts().to_dict() == removed
    assert not set(removed) & set(obs.loc[list(kept), LABEL_COL].astype(str))
    if split_name == "iid":
        assert len(kept) + sum(removed.values()) == len(obs)


def test_no_ood_group_on_both_sides(frozen: tuple[str, pd.DataFrame, Path, SplitMeta]) -> None:
    _, obs, directory, meta = frozen
    split = read_split(directory, "ood")
    check_groups_held_out(obs, split, meta.ood.test_col, meta.ood.val_col)
    assert sorted(obs.loc[list(split.test), meta.ood.test_col].astype(str).unique()) == sorted(
        meta.ood.test_groups
    )


def test_fewshot_subsets_are_nested_and_inside_ood_train(
    frozen: tuple[str, pd.DataFrame, Path, SplitMeta],
) -> None:
    _, obs, directory, meta = frozen
    train_labels = obs.loc[list(read_split(directory, "ood").train), LABEL_COL]
    ranks = read_fewshot_ranks(directory)
    check_fewshot(ranks, train_labels, max(meta.fewshot.ks))
    sizes = train_labels.astype(str).value_counts()
    assert meta.fewshot.short_classes == {
        label: int(n) for label, n in sizes.sort_index().items() if n < max(meta.fewshot.ks)
    }
    for seed in meta.fewshot.seeds:
        previous: set[str] = set()
        for k in meta.fewshot.ks:
            subset = set(fewshot_barcodes(ranks, k, seed))
            assert previous < subset <= set(train_labels.index)
            assert len(subset) == int(sizes.clip(upper=k).sum())
            previous = subset


def test_files_match_the_data_the_config_and_the_doc(
    frozen: tuple[str, pd.DataFrame, Path, SplitMeta],
) -> None:
    name, obs, directory, meta = frozen
    data_sha256 = read_manifest(REPO_ROOT / CONFIG.manifest_path).datasets[name].data_sha256
    assert meta.data_sha256 == data_sha256
    assert meta.spec_sha256 == CONFIG.spec_sha256(name)
    spec = next(dataset for dataset in CONFIG.datasets if dataset.name == name)
    plan = plan_dataset(CONFIG, spec, obs, data_sha256)
    assert {p.name: p.read_text() for p in directory.iterdir()} == plan_files(CONFIG, plan)
    doc = (REPO_ROOT / CONFIG.docs_path).read_text()
    assert "\n".join(render_report([plan], CONFIG, frozen=True).splitlines()[8:]) in doc


# --- Stage 9: splits with several test groups (docs/PLAN_STAGE9.md section 3) ---

SHIFT_NAMES = [spec.name for spec in CONFIG.shift_splits]
D1_DONOR_FOLDS = [name for name in SHIFT_NAMES if name.startswith("d1-donor-")]
INDROP_DONORS = ["inDrop1", "inDrop2", "inDrop3", "inDrop4"]
# Cells per side, from the tables of docs/PLAN_STAGE9.md section 3 (written before the
# split code existed): train, val, then each test group.
PLANNED_SIZES = {
    "d1-donor-f1": (4892, 1705, {"donor": 1909, "tech": 6278}),
    "d1-donor-f2": (3208, 3593, {"donor": 1705, "tech": 6278}),
    "d1-donor-f3": (3614, 1299, {"donor": 3593, "tech": 6278}),
    "d1-donor-f4": (5298, 1909, {"donor": 1299, "tech": 6278}),
    "d4-pbmc": (3222, 3222, {"tech": 13348, "donor": 3362, "both": 7821}),
}


def _obs(dataset: str) -> pd.DataFrame:
    backed = ad.read_h5ad(REPO_ROOT / CONFIG.processed_dir / f"{dataset}.h5ad", backed="r")
    obs = backed.obs.copy()
    backed.file.close()
    return obs


@pytest.fixture(scope="module", params=SHIFT_NAMES)
def shift(request: pytest.FixtureRequest) -> tuple[ShiftSplitSpec, pd.DataFrame, Path, SplitMeta]:
    spec = next(s for s in CONFIG.shift_splits if s.name == request.param)
    directory = REPO_ROOT / CONFIG.splits_dir / spec.directory
    return spec, _obs(spec.dataset), directory, read_meta(directory)


def test_shift_sides_share_no_cell_and_no_group(
    shift: tuple[ShiftSplitSpec, pd.DataFrame, Path, SplitMeta],
) -> None:
    """No donor (D1-donor) or library (D4) is on two sides, and each test group shares
    nothing with train, validation or another test group."""
    spec, obs, directory, _ = shift
    split = read_split(directory, "ood")  # Split rejects repeated or shared barcodes
    groups = read_test_groups(directory)
    check_barcodes_known(obs, split)
    check_labels_in_train(obs, split)
    check_min_train_cells(obs, split, CONFIG.min_train_cells_per_class)
    check_groups_held_out(obs, split, spec.col, spec.col)
    check_test_groups(obs, split, groups, spec.col)

    values = obs[spec.col].astype(str)
    on_side = {
        "train": set(values.loc[list(split.train)]),
        "val": set(values.loc[list(split.val)]),
        **{name: set(values.loc[list(cells)]) for name, cells in groups.items()},
    }
    assert on_side == {
        "train": set(spec.train),
        "val": set(spec.val),
        **{name: set(group) for name, group in spec.test.items()},
    }
    names = sorted(on_side)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            assert not on_side[first] & on_side[second]
    fitted_on = {*split.train, *split.val}
    for cells in groups.values():
        assert not fitted_on & set(cells)


def test_shift_split_sizes_are_the_planned_ones(
    shift: tuple[ShiftSplitSpec, pd.DataFrame, Path, SplitMeta],
) -> None:
    spec, obs, directory, meta = shift
    split = read_split(directory, "ood")
    groups = read_test_groups(directory)
    sizes = (len(split.train), len(split.val), {name: len(c) for name, c in groups.items()})
    assert sizes == PLANNED_SIZES[spec.name]
    assert meta.ood.removed == {}
    assert len(split.train) + len(split.val) + len(split.test) == len(obs) == meta.n_cells
    assert meta.iid is None
    assert not (directory / "iid.csv").exists()


def test_shift_fewshot_subsets_are_nested_and_inside_train(
    shift: tuple[ShiftSplitSpec, pd.DataFrame, Path, SplitMeta],
) -> None:
    _, obs, directory, meta = shift
    train_labels = obs.loc[list(read_split(directory, "ood").train), LABEL_COL]
    ranks = read_fewshot_ranks(directory)
    check_fewshot(ranks, train_labels, max(meta.fewshot.ks))
    sizes = train_labels.astype(str).value_counts()
    for seed in meta.fewshot.seeds:
        previous: set[str] = set()
        for k in meta.fewshot.ks:
            subset = set(fewshot_barcodes(ranks, k, seed))
            assert previous < subset <= set(train_labels.index)
            assert len(subset) == int(sizes.clip(upper=k).sum())
            previous = subset


def test_shift_files_match_the_data_the_config_and_the_doc(
    shift: tuple[ShiftSplitSpec, pd.DataFrame, Path, SplitMeta],
) -> None:
    spec, obs, directory, meta = shift
    data_sha256 = read_manifest(REPO_ROOT / CONFIG.manifest_path).datasets[spec.dataset].data_sha256
    assert meta.data_sha256 == data_sha256
    assert meta.spec_sha256 == CONFIG.shift_spec_sha256(spec.name)
    plan = plan_shift(CONFIG, spec, obs, data_sha256)
    assert {p.name: p.read_text() for p in directory.iterdir() if p.is_file()} == shift_files(
        CONFIG, plan
    )
    doc = (REPO_ROOT / CONFIG.docs_path).read_text()
    assert "\n".join(render_shift(plan, CONFIG)) in doc


def test_d1_donor_folds_follow_the_stated_rule() -> None:
    """Each donor is held out once; validation is the next donor in name order, wrapping;
    the `tech` group is the test side of the v1.0 D1 OOD split, cell for cell."""
    assert len(D1_DONOR_FOLDS) == 4
    obs = _obs("d1-pancreas")
    v1_test = set(read_split(REPO_ROOT / CONFIG.splits_dir / "d1-pancreas", "ood").test)
    held_out: list[str] = []
    donor_cells: list[str] = []
    for name in D1_DONOR_FOLDS:
        spec = next(s for s in CONFIG.shift_splits if s.name == name)
        (test_donor,) = spec.test["donor"]
        position = INDROP_DONORS.index(test_donor)
        assert spec.val == [INDROP_DONORS[(position + 1) % 4]]
        assert sorted([*spec.train, *spec.val, test_donor]) == INDROP_DONORS
        groups = read_test_groups(REPO_ROOT / CONFIG.splits_dir / spec.directory)
        assert set(groups["tech"]) == v1_test
        held_out.append(test_donor)
        donor_cells += groups["donor"]
    assert sorted(held_out) == INDROP_DONORS
    indrop = obs.index[obs["batch"].astype(str) == "indrop"]
    assert len(donor_cells) == len(set(donor_cells)) == 8506
    assert set(donor_cells) == set(indrop)


def test_d4_groups_isolate_technology_and_sample() -> None:
    spec = next(s for s in CONFIG.shift_splits if s.name == "d4-pbmc")
    obs = _obs("d4-pbmc")
    directory = REPO_ROOT / CONFIG.splits_dir / spec.directory
    split = read_split(directory, "ood")
    groups = read_test_groups(directory)

    def seen(cells: tuple[str, ...], column: str) -> set[str]:
        return set(obs.loc[list(cells), column].astype(str))

    ten_x_v2 = {"10x Chromium V2", "10x Chromium V2 A", "10x Chromium V2 B"}
    assert seen(split.train, "method") == {"10x Chromium V2 A"}
    assert seen(split.val, "method") == {"10x Chromium V2 B"}
    assert seen(split.train, "donor") == seen(split.val, "donor") == {"pbmc1"}
    assert seen(groups["tech"], "donor") == {"pbmc1"}
    assert not seen(groups["tech"], "method") & ten_x_v2
    assert seen(groups["donor"], "donor") == {"pbmc2"}
    assert seen(groups["donor"], "method") == {"10x Chromium V2"}
    assert seen(groups["both"], "donor") == {"pbmc2"}
    assert not seen(groups["both"], "method") & ten_x_v2
    assert len(seen((*split.train, *split.val, *split.test), "batch")) == 14
