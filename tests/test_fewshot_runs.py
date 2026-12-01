"""Few-shot runs: no validation labels, hyperparameters from the full-data run, and the
unlabelled training pool for semi-supervised models only."""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from anndata import AnnData

from scfm_bench import runner
from scfm_bench.config import RunConfig
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.base import CellTypeModel, FloatArray
from scfm_bench.models.registry import MODEL_KINDS
from scfm_bench.provenance import RunRecord
from scfm_bench.splits.files import read_fewshot_train, read_split
from scfm_bench.splits.spec import SplitsConfig

from .test_baselines import PARAMS

Frozen = tuple[RunConfig, SplitsConfig, Path]
SEEN: dict[str, Any] = {}


class Spy(CellTypeModel):
    def fit(
        self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
    ) -> None:
        SEEN.update(train=train, val=val, unlabelled=unlabelled)
        self.classes_ = sorted(train.obs[LABEL_COL].unique())

    def predict_proba(self, adata: AnnData) -> FloatArray:
        return np.full((adata.n_obs, len(self.classes_)), 1 / len(self.classes_))


class SemiSupervisedSpy(Spy):
    uses_unlabelled: ClassVar[bool] = True


@pytest.fixture(autouse=True)
def _spies(monkeypatch: pytest.MonkeyPatch) -> None:
    SEEN.clear()
    monkeypatch.setitem(MODEL_KINDS, "spy", Spy)
    monkeypatch.setitem(MODEL_KINDS, "semi", SemiSupervisedSpy)


def _config(
    frozen: Frozen, kind: str, k: int | None, params: dict[str, Any] | None = None
) -> RunConfig:
    model = {"name": kind.replace("_", "-"), "kind": kind, "params": params or {}}
    return RunConfig.model_validate({**frozen[0].model_dump(), "model": model, "k": k})


def _record(run_dir: Path) -> RunRecord:
    return RunRecord.model_validate_json((run_dir / runner.RUN_RECORD_FILE).read_text())


def test_full_data_run_gives_the_model_labelled_validation_cells(
    frozen: Frozen, tmp_path: Path
) -> None:
    record = _record(runner.run(_config(frozen, "spy", None), 0, tmp_path / "runs").run_dir)
    assert LABEL_COL in SEEN["val"].obs.columns
    assert list(SEEN["val"].obs_names) == list(read_split(frozen[2], "ood").val)
    assert SEEN["unlabelled"] is None
    assert record.val_labels_given
    assert record.n_val == SEEN["val"].n_obs
    assert record.n_unlabelled == 0


def test_few_shot_run_gives_no_validation_labels_and_only_the_k_cells(
    frozen: Frozen, tmp_path: Path
) -> None:
    record = _record(runner.run(_config(frozen, "spy", 5), 1, tmp_path / "runs").run_dir)
    assert SEEN["val"] is None
    assert SEEN["unlabelled"] is None
    assert sorted(SEEN["train"].obs_names) == list(read_fewshot_train(frozen[2], 5, seed=1))
    assert SEEN["train"].obs[LABEL_COL].value_counts().max() == 5
    assert not record.val_labels_given
    assert (record.n_train, record.n_val, record.n_unlabelled) == (SEEN["train"].n_obs, 0, 0)


def test_semi_supervised_model_gets_the_whole_train_side_without_labels(
    frozen: Frozen, tmp_path: Path
) -> None:
    record = _record(runner.run(_config(frozen, "semi", 5), 1, tmp_path / "runs").run_dir)
    pool = read_split(frozen[2], "ood").train
    assert SEEN["val"] is None
    assert list(SEEN["unlabelled"].obs_names) == list(pool)
    assert LABEL_COL not in SEEN["unlabelled"].obs.columns
    assert SEEN["train"].n_obs < len(pool)
    assert record.n_unlabelled == len(pool)

    SEEN.clear()
    full = _record(runner.run(_config(frozen, "semi", None), 1, tmp_path / "runs").run_dir)
    assert SEEN["unlabelled"] is None
    assert full.n_unlabelled == 0


def test_few_shot_run_takes_its_hyperparameters_from_the_full_data_run(
    frozen: Frozen, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    few = _config(frozen, "pca_knn", 10, PARAMS["pca_knn"])
    with pytest.raises(ValueError, match=r"which is not complete .* run it first"):
        runner.run(few, 0, runs)
    assert not runs.exists() or not list(runs.iterdir())

    full = _record(runner.run(_config(frozen, "pca_knn", None, PARAMS["pca_knn"]), 0, runs).run_dir)
    assert full.selection is not None
    assert len(full.selection) == 4
    assert full.selected_params in [row["params"] for row in full.selection]
    assert full.hyperparameters_from is None

    record = _record(runner.run(few, 0, runs).run_dir)
    assert record.hyperparameters_from == full.run_id
    assert record.selected_params == full.selected_params
    # The runner tells the model it is a few-shot run: k=10 on 5 classes is 50 cells, so
    # the rank is min(10, 50 // 5) and the neighbours are at most 10.
    assert record.fit_info["pca_rank"] == 10
    assert record.fit_info["selected_fit"]["n_neighbors_used"] <= 10
    assert full.fit_info["selected_fit"]["n_neighbors_used"] == full.selected_params["n_neighbors"]
    assert record.selection is None
    assert not record.val_labels_given
    # The run id and the config hash are those of the grid config, not of the one candidate.
    assert record.config["model"]["params"]["grid"] == PARAMS["pca_knn"]["grid"]

    # Another seed has no full-data run of its own yet, so it cannot borrow this one.
    with pytest.raises(ValueError, match="run it first"):
        runner.run(few, 1, runs)


def test_majority_baseline_runs_on_full_data_only(frozen: Frozen, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'majority' runs on full training data only, found k=5"):
        runner.run(frozen[0].model_copy(update={"k": 5}), 0, tmp_path / "runs")
