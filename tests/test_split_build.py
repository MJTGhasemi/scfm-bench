"""The split build end to end on a small fixture: plan, report, freeze, read back, run."""

from pathlib import Path

import pandas as pd
import pytest
from anndata import AnnData

from scfm_bench import runner
from scfm_bench.config import H5adDatasetConfig, RunConfig
from scfm_bench.data.schema import DONOR_COL, LABEL_COL
from scfm_bench.provenance import RunRecord, adata_sha256
from scfm_bench.splits.build import plan_dataset, plan_files
from scfm_bench.splits.files import (
    read_fewshot_train,
    read_meta,
    read_split,
    write_frozen,
)
from scfm_bench.splits.report import ood_table, render_report, small_test_classes
from scfm_bench.splits.spec import SplitsConfig
from scfm_bench.splits.split import SplitError

from .conftest import NAME, splits_config


def test_frozen_files_round_trip(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    _, config, directory = frozen
    plan = plan_dataset(config, config.datasets[0], adata.obs, adata_sha256(adata))
    assert sorted(p.name for p in directory.iterdir()) == [
        "fewshot.csv",
        "iid.csv",
        "ood.csv",
        "splits.json",
    ]
    assert read_split(directory, "ood") == plan.ood.split
    assert read_split(directory, "iid") == plan.iid.split
    meta = read_meta(directory)
    assert meta.data_sha256 == adata_sha256(adata)
    assert meta.ood.test_groups == ["donor_4"]
    assert meta.ood.n_train + meta.ood.n_val + meta.ood.n_test == adata.n_obs
    train = set(plan.ood.split.train)
    five, ten = (set(read_fewshot_train(directory, k, seed=1)) for k in (5, 10))
    assert five < ten <= train
    with pytest.raises(SplitError, match="no few-shot subset for k=7"):
        read_fewshot_train(directory, 7, seed=0)


def test_freezing_is_idempotent_but_refuses_a_change(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path], tmp_path: Path
) -> None:
    _, config, directory = frozen
    plan = plan_dataset(config, config.datasets[0], adata.obs, adata_sha256(adata))
    before = {p.name: p.read_text() for p in directory.iterdir()}
    assert not write_frozen(directory, plan_files(config, plan))

    changed = splits_config(tmp_path, val_donor="donor_2")
    other = plan_dataset(changed, changed.datasets[0], adata.obs, adata_sha256(adata))
    with pytest.raises(SplitError, match="is frozen"):
        write_frozen(directory, plan_files(changed, other))
    assert {p.name: p.read_text() for p in directory.iterdir()} == before
    assert changed.spec_sha256(NAME) != config.spec_sha256(NAME)


def test_edited_split_file_is_rejected(frozen: tuple[RunConfig, SplitsConfig, Path]) -> None:
    run_config, _, directory = frozen
    path = directory / "ood.csv"
    lines = path.read_text().splitlines()
    barcode, side = lines[1].split(",")
    lines[1] = f"{barcode},{'train' if side != 'train' else 'test'}"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(SplitError, match="changed after it was frozen"):
        runner.load_dataset(run_config, seed=0)


def test_report_tables_match_the_data(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    _, config, _ = frozen
    spec = config.datasets[0]
    plan = plan_dataset(config, spec, adata.obs, adata_sha256(adata))
    table = ood_table(adata.obs, spec.ood, plan.ood)
    held_out = adata.obs[adata.obs[DONOR_COL] == "donor_4"]
    assert table["test"].to_dict() == held_out[LABEL_COL].value_counts().sort_index().to_dict()
    by_batch = [c for c in table.columns if c.startswith("test: ")]
    assert by_batch == ["test: batch_0"]
    assert (table[by_batch].sum(axis=1) == table["test"]).all()
    assert table[["train", "val", "test"]].to_numpy().sum() == adata.n_obs
    small = small_test_classes(table, threshold=20)
    assert set(small.index) == set(table.index[table["test"] < 20])

    proposal = render_report([plan], config, frozen=False)
    assert "PROPOSAL. No split file has been written." in proposal
    assert "### Alternative OOD split, not used: other" in proposal
    assert "PROPOSAL" not in render_report([plan], config, frozen=True)


def test_runner_uses_frozen_splits(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path], tmp_path: Path
) -> None:
    run_config, _, directory = frozen
    split = read_split(directory, "ood")
    outcome = runner.run(run_config, seed=0, results_dir=tmp_path / "runs")
    predictions = pd.read_parquet(outcome.run_dir / runner.PREDICTIONS_FILE)
    record = RunRecord.model_validate_json((outcome.run_dir / runner.RUN_RECORD_FILE).read_text())
    assert predictions["barcode"].tolist() == list(split.test)
    assert predictions["y_true"].tolist() == adata.obs.loc[list(split.test), LABEL_COL].tolist()
    assert (record.n_train, record.n_val, record.n_test) == (
        len(split.train),
        len(split.val),
        len(split.test),
    )
    assert record.split_sha256 == split.sha256()

    iid = runner.run(run_config.model_copy(update={"split": "iid"}), 0, tmp_path / "runs")
    assert RunRecord.model_validate_json(
        (iid.run_dir / runner.RUN_RECORD_FILE).read_text()
    ).n_test == len(read_split(directory, "iid").test)


def test_runner_few_shot_loads_the_k_subset_and_its_pool(
    frozen: tuple[RunConfig, SplitsConfig, Path],
) -> None:
    run_config, _, directory = frozen
    few = run_config.model_copy(update={"k": 5})
    loaded = runner.load_dataset(few, seed=1)
    assert loaded.split.train == read_fewshot_train(directory, 5, seed=1)
    assert loaded.split.test == read_split(directory, "ood").test
    assert loaded.adata.obs.loc[list(loaded.split.train), LABEL_COL].value_counts().max() == 5
    assert loaded.train_pool == read_split(directory, "ood").train
    assert runner.load_dataset(run_config, seed=1).train_pool is None

    with pytest.raises(ValueError, match="'ood' train side only"):
        runner.load_dataset(few.model_copy(update={"split": "iid"}), seed=1)
    with pytest.raises(SplitError, match="no few-shot subset"):
        runner.load_dataset(few, seed=7)


def test_runner_rejects_data_the_splits_were_not_frozen_on(
    adata: AnnData, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    run_config, _, _ = frozen
    dataset = run_config.dataset
    assert isinstance(dataset, H5adDatasetConfig)
    relabelled = adata.copy()
    relabelled.obs[LABEL_COL] = relabelled.obs[LABEL_COL].astype(str).replace({"type_0": "type_1"})
    relabelled.write_h5ad(dataset.path)
    with pytest.raises(ValueError, match="were frozen on"):
        runner.load_dataset(run_config, seed=0)


def test_runner_rejects_k_on_the_synthetic_dataset(smoke_config: RunConfig) -> None:
    with pytest.raises(ValueError, match="no few-shot subsets"):
        runner.load_dataset(smoke_config.model_copy(update={"k": 5}), seed=0)
