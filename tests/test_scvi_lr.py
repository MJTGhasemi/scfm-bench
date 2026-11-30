"""B5. Needs the `scvi` extra; run on its own with `pytest -m scvi` (see `make test`):
PyTorch and LightGBM must not be loaded into one process on macOS."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from anndata import AnnData

from scfm_bench.data.schema import DONOR_COL, LABEL_COL
from scfm_bench.models.scvi_lr import ScviLrModel
from scfm_bench.models.selection import macro_f1_on, single_candidate_params

scvi = pytest.importorskip("scvi")
pytestmark = pytest.mark.scvi


def _params(cache_dir: Path) -> dict[str, Any]:
    return {
        "n_top_genes": 100,
        "target_sum": 10000,
        "n_latent": 5,
        "n_hidden": 32,
        "n_layers": 1,
        "max_epochs": 30,
        "batch_size": 64,
        "accelerator": "cpu",
        "max_iter_lbfgs": 200,
        "cache_dir": cache_dir,
        "grid": {"C": [0.1, 1.0]},
    }


def _sides(adata: AnnData) -> tuple[AnnData, AnnData, AnnData]:
    donor = adata.obs[DONOR_COL]
    train = adata[donor.isin(["donor_0", "donor_1", "donor_2"]).to_numpy()].copy()
    return (
        train,
        adata[(donor == "donor_3").to_numpy()].copy(),
        adata[(donor == "donor_4").to_numpy()].copy(),
    )


@pytest.fixture
def trained_on(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Records the cells of every scVI model that is trained."""
    seen: list[list[str]] = []
    original = scvi.model.SCVI.train

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(list(self.adata.obs_names))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(scvi.model.SCVI, "train", spy)
    return seen


def test_scvi_is_trained_on_training_cells_only_and_the_model_learns(
    adata: AnnData, tmp_path: Path, trained_on: list[list[str]]
) -> None:
    train, val, test = _sides(adata)
    model = ScviLrModel(_params(tmp_path / "cache"), seed=0)
    model.fit(train, val)
    proba = model.predict_proba(test)

    assert trained_on == [list(train.obs_names)]
    assert model.fit_info_["scvi_cache_hit"] is False
    assert model.fit_info_["scvi_train_cells"] == train.n_obs
    assert len(model.selection_) == 2
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert macro_f1_on(test.obs[LABEL_COL].astype(str).tolist(), model.predict(test)) > 0.8
    assert model.embed(test).shape == (test.n_obs, 5)


def test_second_fit_reuses_the_cached_model_and_latent_vectors(
    adata: AnnData, tmp_path: Path, trained_on: list[list[str]]
) -> None:
    train, val, test = _sides(adata)
    first = ScviLrModel(_params(tmp_path / "cache"), seed=0)
    first.fit(train, val)
    expected = first.predict_proba(test[:30].copy())

    second = ScviLrModel(_params(tmp_path / "cache"), seed=0)
    second.fit(train, val)
    assert second.fit_info_["scvi_cache_hit"] is True
    assert len(trained_on) == 1
    np.testing.assert_allclose(second.predict_proba(test[:30].copy()), expected, atol=1e-9)
    # Cells that were never embedded are embedded by the model loaded from the cache.
    assert second.predict_proba(test[30:].copy()).shape[0] == test.n_obs - 30

    # Another seed, or other training cells, is another model.
    ScviLrModel(_params(tmp_path / "cache"), seed=1).fit(train, val)
    ScviLrModel(_params(tmp_path / "cache"), seed=0).fit(train[:200].copy(), val)
    assert len(trained_on) == 3
    assert trained_on[2] == list(train.obs_names[:200])


def test_few_shot_trains_scvi_on_the_unlabelled_pool_and_the_head_on_k_cells(
    adata: AnnData, tmp_path: Path, trained_on: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    train, val, test = _sides(adata)
    params = _params(tmp_path / "cache")
    full = ScviLrModel(params, seed=0)
    full.fit(train, val)

    head_rows: list[int] = []
    original = ScviLrModel._fit_estimator

    def spy(self: ScviLrModel, X: Any, y: Any, candidate: Any) -> Any:
        head_rows.append(len(y))
        return original(self, X, y, candidate)

    monkeypatch.setattr(ScviLrModel, "_fit_estimator", spy)
    few = train[train.obs.groupby(LABEL_COL, observed=True).head(5).index].copy()
    pool = train.copy()
    del pool.obs[LABEL_COL]
    model = ScviLrModel(single_candidate_params(params, full.selected_params_), seed=0)
    model.fit(few, None, pool)

    # Same cells, genes, settings and seed as the full-data run: the cached scVI is reused.
    assert model.fit_info_["scvi_cache_hit"] is True
    assert model.fit_info_["scvi_train_cells"] == train.n_obs
    assert len(trained_on) == 1
    assert head_rows == [25]
    assert ScviLrModel.uses_unlabelled
    assert macro_f1_on(test.obs[LABEL_COL].astype(str).tolist(), model.predict(test)) > 0.6

    with pytest.raises(ValueError, match="labelled cells are not in the unlabelled pool"):
        ScviLrModel(single_candidate_params(params, {"C": 1.0}), seed=0).fit(
            few, None, pool[:50].copy()
        )
