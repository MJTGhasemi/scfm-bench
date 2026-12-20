"""Splits with several named test groups (Stage 9): construction, checks, files, runner."""

from pathlib import Path

import pytest
from anndata import AnnData
from pydantic import ValidationError

from scfm_bench import runner
from scfm_bench.config import RunConfig
from scfm_bench.data.schema import DONOR_COL
from scfm_bench.provenance import adata_sha256
from scfm_bench.splits.build import plan_shift, shift_files
from scfm_bench.splits.checks import check_groups_held_out, check_test_groups
from scfm_bench.splits.files import (
    read_fewshot_train,
    read_meta,
    read_split,
    read_test_groups,
    write_frozen,
)
from scfm_bench.splits.make_splits import make_shift_split
from scfm_bench.splits.report import render_report
from scfm_bench.splits.spec import ShiftSplitSpec, SplitsConfig
from scfm_bench.splits.split import Split, SplitError

from .conftest import NAME, splits_config

SHIFT = {
    "name": "fixture-shift",
    "dataset": NAME,
    "directory": "fixture-shift/f1",
    "description": "Train on donors 0 and 1, validate on 2; two test groups.",
    "col": DONOR_COL,
    "train": ["donor_0", "donor_1"],
    "val": ["donor_2"],
    "test": {"near": ["donor_3"], "far": ["donor_4"]},
}


def _config(tmp_path: Path, **changes: object) -> SplitsConfig:
    base = splits_config(tmp_path).model_dump(mode="json")
    return SplitsConfig.model_validate({**base, "shift_splits": [{**SHIFT, **changes}]})


def test_whole_values_go_to_one_side_and_groups_partition_test(
    adata: AnnData, tmp_path: Path
) -> None:
    config = _config(tmp_path)
    spec = config.shift_splits[0]
    result = make_shift_split(adata.obs, spec, config.min_train_cells_per_class)
    donors = adata.obs[DONOR_COL].astype(str)
    assert set(donors.loc[list(result.split.train)]) == {"donor_0", "donor_1"}
    assert set(donors.loc[list(result.split.val)]) == {"donor_2"}
    assert set(donors.loc[list(result.test_groups["near"])]) == {"donor_3"}
    assert set(donors.loc[list(result.test_groups["far"])]) == {"donor_4"}
    grouped = [b for cells in result.test_groups.values() for b in cells]
    assert sorted(grouped) == sorted(result.split.test)
    kept = len(result.split.train) + len(result.split.val) + len(result.split.test)
    assert kept + result.n_removed == adata.n_obs
    check_groups_held_out(adata.obs, result.split, spec.col, spec.col)
    check_test_groups(adata.obs, result.split, result.test_groups, spec.col)


def test_result_does_not_depend_on_row_order(adata: AnnData, tmp_path: Path) -> None:
    config = _config(tmp_path)
    spec = config.shift_splits[0]
    first = make_shift_split(adata.obs, spec, 10)
    second = make_shift_split(adata.obs.iloc[::-1], spec, 10)
    assert first == second


def test_a_value_on_no_side_or_absent_from_the_data_is_refused(
    adata: AnnData, tmp_path: Path
) -> None:
    left_out = _config(tmp_path, test={"near": ["donor_3"]}).shift_splits[0]
    with pytest.raises(SplitError, match=r"values \['donor_4'\] .* are on no side"):
        make_shift_split(adata.obs, left_out, 10)
    absent = _config(tmp_path, test={"near": ["donor_3"], "far": ["donor_4", "donor_9"]})
    with pytest.raises(SplitError, match=r"values \['donor_9'\] not found"):
        make_shift_split(adata.obs, absent.shift_splits[0], 10)


def test_spec_refuses_a_value_on_two_sides() -> None:
    with pytest.raises(ValidationError, match="'donor_2' is given to both val and test group"):
        ShiftSplitSpec.model_validate({**SHIFT, "test": {"near": ["donor_2"], "far": ["donor_4"]}})
    with pytest.raises(ValidationError, match="test group 'far' names no value"):
        ShiftSplitSpec.model_validate({**SHIFT, "test": {"near": ["donor_3"], "far": []}})


def test_check_test_groups_catches_each_violation(adata: AnnData, tmp_path: Path) -> None:
    config = _config(tmp_path)
    spec = config.shift_splits[0]
    result = make_shift_split(adata.obs, spec, 10)
    split, groups = result.split, result.test_groups
    near, far = groups["near"], groups["far"]

    with pytest.raises(SplitError, match="is in test groups 'near' and 'far'"):
        check_test_groups(adata.obs, split, {"near": near, "far": (*far, near[0])}, spec.col)
    with pytest.raises(SplitError, match="1 test cells are in no group"):
        check_test_groups(adata.obs, split, {"near": near, "far": far[1:]}, spec.col)
    with pytest.raises(SplitError, match="1 grouped cells are not test cells"):
        check_test_groups(adata.obs, split, {"near": near, "far": (*far, split.train[0])}, spec.col)
    with pytest.raises(SplitError, match="test group 'far' is empty"):
        check_test_groups(adata.obs, split, {"near": (*near, *far), "far": ()}, spec.col)
    # One donor's cells split between two groups: a shared value of the column.
    with pytest.raises(SplitError, match=r"values \['donor_4'\] .* test groups 'far' and 'near'"):
        check_test_groups(adata.obs, split, {"near": (*near, far[0]), "far": far[1:]}, spec.col)
    # A training donor's cell moved to test is caught by the held-out check.
    leaky = Split("leaky", split.train[1:], split.val, (*split.test, split.train[0]))
    with pytest.raises(SplitError, match="appear on both sides"):
        check_groups_held_out(adata.obs, leaky, spec.col, spec.col)


def test_files_round_trip_and_the_runner_reads_the_split(adata: AnnData, tmp_path: Path) -> None:
    config = _config(tmp_path)
    spec = config.shift_splits[0]
    plan = plan_shift(config, spec, adata.obs, adata_sha256(adata))
    directory = config.splits_dir / spec.directory
    files = shift_files(config, plan)
    assert write_frozen(directory, files)
    assert not write_frozen(directory, files)
    assert sorted(p.name for p in directory.iterdir()) == [
        "fewshot.csv",
        "ood.csv",
        "splits.json",
        "test_groups.csv",
    ]
    assert read_split(directory, "ood").sha256() == plan.result.split.sha256()
    assert read_test_groups(directory) == plan.result.test_groups
    with pytest.raises(SplitError, match="has no iid split"):
        read_split(directory, "iid")
    meta = read_meta(directory)
    assert meta.iid is None
    assert (meta.dataset, meta.processed_dataset) == ("fixture-shift", NAME)
    assert meta.test_groups is not None
    assert meta.test_groups.groups == {"near": ["donor_3"], "far": ["donor_4"]}
    assert sum(meta.test_groups.n_test.values()) == meta.ood.n_test
    assert '"iid"' not in (directory / "splits.json").read_text()
    train = set(plan.result.split.train)
    five, ten = (set(read_fewshot_train(directory, k, seed=1)) for k in (5, 10))
    assert five < ten <= train

    path = tmp_path / f"{NAME}.h5ad"
    adata.write_h5ad(path)
    run_config = RunConfig.model_validate(
        {
            "dataset": {"name": spec.name, "kind": "h5ad", "path": path, "splits_dir": directory},
            "model": {"name": "majority", "kind": "majority"},
            "split": "ood",
            "regime": "scratch",
        }
    )
    loaded = runner.load_dataset(run_config, seed=0)
    assert loaded.split.sha256() == plan.result.split.sha256()


def test_changed_files_are_refused(adata: AnnData, tmp_path: Path) -> None:
    config = _config(tmp_path)
    spec = config.shift_splits[0]
    plan = plan_shift(config, spec, adata.obs, adata_sha256(adata))
    directory = config.splits_dir / spec.directory
    write_frozen(directory, shift_files(config, plan))

    other = _config(tmp_path, train=["donor_0", "donor_2"], val=["donor_1"])
    changed = plan_shift(other, other.shift_splits[0], adata.obs, adata_sha256(adata))
    with pytest.raises(SplitError, match="is frozen and the build would change"):
        write_frozen(directory, shift_files(other, changed))

    groups = directory / "test_groups.csv"
    text = groups.read_text()
    groups.write_text(text.replace(",near\n", ",far\n", 1))
    with pytest.raises(SplitError, match="was changed after it was frozen"):
        read_test_groups(directory)


def test_v1_metadata_text_and_spec_hash_are_unchanged_by_shift_splits(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path], tmp_path: Path
) -> None:
    """Adding shift splits to a config must not change the other splits' files or hashes."""
    _, plain, directory = frozen
    with_shift = _config(tmp_path)
    assert with_shift.spec_sha256(NAME) == plain.spec_sha256(NAME)
    text = (directory / "splits.json").read_text()
    assert "processed_dataset" not in text
    assert '"test_groups": null' not in text
    assert read_meta(directory).iid is not None


def test_report_has_a_section_only_when_there_are_shift_splits(
    adata: AnnData, tmp_path: Path
) -> None:
    config = _config(tmp_path)
    plan = plan_shift(config, config.shift_splits[0], adata.obs, adata_sha256(adata))
    assert "several test groups" not in render_report([], config, frozen=True)
    report = render_report([], config, True, [plan])
    assert "### fixture-shift" in report
    assert "| cell_type | train | val | test: near | test: far | test |" in report
    assert f"| fixture-shift | {len(plan.result.split.train)} |" in report
