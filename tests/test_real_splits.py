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
from scfm_bench.splits.build import plan_dataset, plan_files
from scfm_bench.splits.checks import (
    check_barcodes_known,
    check_fewshot,
    check_groups_held_out,
    check_labels_in_train,
    check_min_train_cells,
)
from scfm_bench.splits.fewshot import fewshot_barcodes
from scfm_bench.splits.files import SplitMeta, read_fewshot_ranks, read_meta, read_split
from scfm_bench.splits.report import render_report
from scfm_bench.splits.spec import load_splits_config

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
