import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scfm_bench import runner
from scfm_bench.config import RunConfig
from scfm_bench.data.schema import DONOR_COL, LABEL_COL
from scfm_bench.models.base import CellTypeModel, FloatArray
from scfm_bench.models.registry import MODEL_KINDS
from scfm_bench.provenance import RunRecord, file_sha256

from .conftest import REPO_ROOT, SMOKE_CONFIG


def _with_model_kind(config: RunConfig, kind: str) -> RunConfig:
    return config.model_copy(update={"model": config.model.model_copy(update={"kind": kind})})


def test_run_writes_predictions_and_record(
    smoke_config: RunConfig, adata: AnnData, tmp_path: Path
) -> None:
    outcome = runner.run(smoke_config, seed=0, results_dir=tmp_path)
    assert not outcome.skipped
    assert outcome.run_dir.parent == tmp_path

    predictions = pd.read_parquet(outcome.run_dir / runner.PREDICTIONS_FILE)
    record = RunRecord.model_validate_json((outcome.run_dir / runner.RUN_RECORD_FILE).read_text())

    test_cells = adata.obs[adata.obs[DONOR_COL] == "donor_4"]
    assert predictions["barcode"].tolist() == test_cells.index.tolist()
    assert predictions["y_true"].tolist() == test_cells[LABEL_COL].tolist()
    proba_cols = [f"{runner.PROBA_PREFIX}{c}" for c in record.classes]
    assert predictions.columns.tolist() == ["barcode", "y_true", "y_pred", *proba_cols]
    np.testing.assert_allclose(predictions[proba_cols].sum(axis=1), 1.0)

    train_labels = adata.obs.loc[adata.obs[DONOR_COL].isin(["donor_0", "donor_1", "donor_2"])]
    majority = train_labels[LABEL_COL].value_counts().idxmax()
    assert set(predictions["y_pred"]) == {majority}

    assert record.status == runner.STATUS_COMPLETE
    assert record.seed == 0
    assert record.config_sha256 == smoke_config.sha256()
    assert record.predictions_sha256 == file_sha256(outcome.run_dir / runner.PREDICTIONS_FILE)
    assert (record.n_train, record.n_val, record.n_test) == (
        len(train_labels),
        int((adata.obs[DONOR_COL] == "donor_3").sum()),
        len(test_cells),
    )
    assert record.n_train + record.n_val + record.n_test == 500
    assert record.packages["python"].startswith("3.")
    assert record.timings.total_s >= record.timings.fit_s >= 0
    assert not list(tmp_path.glob(".tmp-*"))


def test_completed_run_is_skipped_and_untouched(smoke_config: RunConfig, tmp_path: Path) -> None:
    first = runner.run(smoke_config, seed=0, results_dir=tmp_path)
    before = (first.run_dir / runner.RUN_RECORD_FILE).read_text()
    second = runner.run(smoke_config, seed=0, results_dir=tmp_path)
    assert second.skipped
    assert second.run_dir == first.run_dir
    assert (first.run_dir / runner.RUN_RECORD_FILE).read_text() == before


@pytest.mark.parametrize("damage", ["truncate_record", "wrong_status", "no_predictions"])
def test_incomplete_run_is_rerun(smoke_config: RunConfig, tmp_path: Path, damage: str) -> None:
    run_dir = runner.run(smoke_config, seed=0, results_dir=tmp_path).run_dir
    record_path = run_dir / runner.RUN_RECORD_FILE
    if damage == "truncate_record":
        record_path.write_text(record_path.read_text()[:40])
    elif damage == "wrong_status":
        record_path.write_text(json.dumps({**json.loads(record_path.read_text()), "status": "x"}))
    else:
        (run_dir / runner.PREDICTIONS_FILE).unlink()
    assert not runner.is_complete(run_dir)

    outcome = runner.run(smoke_config, seed=0, results_dir=tmp_path)
    assert not outcome.skipped
    assert runner.is_complete(run_dir)


def test_seed_and_config_change_the_run_id(smoke_config: RunConfig) -> None:
    few_shot = smoke_config.model_copy(update={"k": 5})
    ids = {
        runner.make_run_id(smoke_config, 0),
        runner.make_run_id(smoke_config, 1),
        runner.make_run_id(few_shot, 0),
    }
    assert len(ids) == 3
    assert "__kfull__seed0__" in runner.make_run_id(smoke_config, 0)
    assert "__k5__seed0__" in runner.make_run_id(few_shot, 0)


def test_predictions_are_deterministic(smoke_config: RunConfig, tmp_path: Path) -> None:
    a = runner.run(smoke_config, seed=0, results_dir=tmp_path / "a").run_dir
    b = runner.run(smoke_config, seed=0, results_dir=tmp_path / "b").run_dir
    pd.testing.assert_frame_equal(
        pd.read_parquet(a / runner.PREDICTIONS_FILE), pd.read_parquet(b / runner.PREDICTIONS_FILE)
    )


def test_model_never_sees_test_labels(
    smoke_config: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, list[str]] = {}

    class Spy(CellTypeModel):
        def fit(
            self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
        ) -> None:
            assert val is not None
            seen["fit"] = [*train.obs.columns, *val.obs.columns]
            self.classes_ = sorted(train.obs[LABEL_COL].unique())

        def predict_proba(self, adata: AnnData) -> FloatArray:
            seen["predict"] = list(adata.obs.columns)
            return np.full((adata.n_obs, len(self.classes_)), 1 / len(self.classes_))

    monkeypatch.setitem(MODEL_KINDS, "spy", Spy)
    runner.run(_with_model_kind(smoke_config, "spy"), seed=0, results_dir=tmp_path)
    assert LABEL_COL in seen["fit"]
    assert LABEL_COL not in seen["predict"]
    assert DONOR_COL in seen["predict"]


def test_failed_run_leaves_no_output(
    smoke_config: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unnormalised(CellTypeModel):
        def fit(
            self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
        ) -> None:
            self.classes_ = ["a", "b"]

        def predict_proba(self, adata: AnnData) -> FloatArray:
            return np.full((adata.n_obs, 2), 0.4)

    monkeypatch.setitem(MODEL_KINDS, "bad", Unnormalised)
    with pytest.raises(ValueError, match="must sum to 1"):
        runner.run(_with_model_kind(smoke_config, "bad"), seed=0, results_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("proba", "classes", "message"),
    [
        (np.array([[0.5, 0.5]]), ["a", "a"], "non-empty and unique"),
        (np.array([[0.5, 0.5]]), [], "non-empty and unique"),
        (np.array([[1.0]]), ["a", "b"], "expected \\(1, 2\\)"),
        (np.array([[np.nan, 1.0]]), ["a", "b"], "finite and within"),
        (np.array([[1.5, -0.5]]), ["a", "b"], "finite and within"),
    ],
)
def test_build_predictions_rejects_bad_model_output(
    proba: FloatArray, classes: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        runner.build_predictions(["c0"], ["a"], classes, proba)


def test_synthetic_dataset_rejects_iid_split(smoke_config: RunConfig) -> None:
    with pytest.raises(ValueError, match="only the 'ood' split"):
        runner.load_dataset(smoke_config.model_copy(update={"split": "iid"}), seed=0)


def test_cli_end_to_end(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "scfm_bench.runner", "--config", str(SMOKE_CONFIG)]
    command += ["--seed", "7", "--results-dir", str(tmp_path)]
    first = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert "wrote ->" in first.stderr
    (run_dir,) = tmp_path.iterdir()
    assert "seed7" in run_dir.name
    assert sorted(p.name for p in run_dir.iterdir()) == ["predictions.parquet", "run.json"]

    second = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert "skipped ->" in second.stderr


def test_run_refuses_a_regime_the_model_does_not_implement(
    smoke_config: RunConfig, tmp_path: Path
) -> None:
    config = smoke_config.model_copy(update={"regime": "fine_tune"})
    with pytest.raises(ValueError, match="implements regimes"):
        runner.run(config, seed=0, results_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_cpu_run_records_no_gpu_fields(smoke_config: RunConfig, tmp_path: Path) -> None:
    outcome = runner.run(smoke_config, seed=0, results_dir=tmp_path)
    record = RunRecord.model_validate_json((outcome.run_dir / runner.RUN_RECORD_FILE).read_text())
    assert record.gpu is None


def test_scgpt_models_declare_their_regime_and_gpu() -> None:
    expected = {
        "scgpt_knn": "zero_shot_knn",
        "scgpt_probe": "linear_probe",
        "scgpt_finetune": "fine_tune",
    }
    for kind, regime in expected.items():
        assert MODEL_KINDS[kind].regimes == frozenset({regime})
        assert MODEL_KINDS[kind].uses_gpu
    for kind in ("majority", "lr", "pca_knn", "mlp", "lightgbm", "scvi_lr"):
        assert MODEL_KINDS[kind].regimes == frozenset({"scratch"})
        assert not MODEL_KINDS[kind].uses_gpu


def test_compute_config_holds_the_gpu_price() -> None:
    compute = runner.load_compute_config(REPO_ROOT / "configs" / "compute.yaml")
    assert compute.gpu_hourly_usd > 0
