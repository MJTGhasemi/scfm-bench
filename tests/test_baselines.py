"""B1 to B4 on the synthetic fixture: they learn, and they fit on training cells only."""

from typing import Any

import numpy as np
import pytest
from anndata import AnnData
from sklearn.decomposition import PCA

from scfm_bench.config import ModelConfig
from scfm_bench.data.schema import COUNTS_LAYER, DONOR_COL, LABEL_COL
from scfm_bench.models.majority import MajorityClassModel
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.registry import build_model
from scfm_bench.models.selection import GridSearchModel, macro_f1_on, single_candidate_params

PARAMS: dict[str, dict[str, Any]] = {
    "lr": {
        "n_top_genes": 100,
        "max_iter_lbfgs": 200,
        "max_iter_saga": 30,
        "grid": {"l1_ratio": [0.0, 1.0], "C": [0.1, 1.0], "class_weight": [None, "balanced"]},
    },
    "pca_knn": {
        "n_top_genes": 100,
        "n_components": 10,
        "few_shot_cells_per_component": 5,
        "grid": {"n_neighbors": [5, 15], "weights": ["uniform", "distance"]},
    },
    "mlp": {
        "n_top_genes": 100,
        "hidden_layer_sizes": [32, 16],
        "batch_size": 64,
        "n_steps": 200,
        "grid": {
            "learning_rate_init": [0.001, 0.01],
            "alpha": [0.0001],
            "class_weight": [None, "balanced"],
        },
    },
    "lightgbm": {
        "n_top_genes": 100,
        "n_estimators": 20,
        "min_child_samples": 5,
        "colsample_bytree": 0.5,
        "n_jobs": 1,
        "grid": {"learning_rate": [0.1], "num_leaves": [7, 15], "class_weight": [None, "balanced"]},
    },
}
KINDS = sorted(PARAMS)


def _build(kind: str, seed: int = 0, params: dict[str, Any] | None = None) -> GridSearchModel:
    model = build_model(ModelConfig(name="model", kind=kind, params=params or PARAMS[kind]), seed)
    assert isinstance(model, GridSearchModel)
    return model


def _sides(adata: AnnData) -> tuple[AnnData, AnnData, AnnData]:
    donor = adata.obs[DONOR_COL]
    train = adata[donor.isin(["donor_0", "donor_1", "donor_2"]).to_numpy()].copy()
    return (
        train,
        adata[(donor == "donor_3").to_numpy()].copy(),
        adata[(donor == "donor_4").to_numpy()].copy(),
    )


def _scrambled(adata: AnnData, seed: int) -> AnnData:
    """The same cells with unrelated expression and labels: what a leak would pick up."""
    rng = np.random.default_rng(seed)
    out = adata.copy()
    counts = out.layers[COUNTS_LAYER].toarray()
    counts = rng.permutation(counts, axis=1) * rng.integers(1, 40, size=counts.shape[1])
    out.layers[COUNTS_LAYER] = type(out.layers[COUNTS_LAYER])(counts)
    out.obs[LABEL_COL] = rng.permutation(out.obs[LABEL_COL].to_numpy())
    return out


def _preprocessing_state(model: GridSearchModel) -> list[np.ndarray]:
    preprocessor: ExpressionPreprocessor = model.preprocessor  # type: ignore[attr-defined]
    state = [np.array(preprocessor.genes_)]
    if preprocessor.mean_ is not None and preprocessor.std_ is not None:
        state += [preprocessor.mean_, preprocessor.std_]
    pca = getattr(model, "pca", None)
    if pca is not None:
        state += [pca.mean_, pca.components_]
    return state


@pytest.mark.parametrize("kind", KINDS)
def test_baseline_learns_and_returns_valid_probabilities(kind: str, adata: AnnData) -> None:
    train, val, test = _sides(adata)
    model = _build(kind)
    model.fit(train, val)
    proba = model.predict_proba(test)

    assert model.classes_ == sorted(train.obs[LABEL_COL].unique())
    assert proba.shape == (test.n_obs, len(model.classes_))
    assert proba.dtype == np.float64
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert len(model.selection_) == len(model.candidates) > 1
    assert model.selected_params_ in model.candidates

    y_test = test.obs[LABEL_COL].astype(str).tolist()
    floor = MajorityClassModel({}, 0)
    floor.fit(train)
    assert macro_f1_on(y_test, model.predict(test)) > 0.9
    assert macro_f1_on(y_test, floor.predict(test)) < 0.2


@pytest.mark.parametrize("kind", KINDS)
def test_preprocessing_is_fitted_on_training_cells_only(kind: str, adata: AnnData) -> None:
    train, val, test = _sides(adata)
    reference = _build(kind)
    reference.fit(train, val)
    state = [a.copy() for a in _preprocessing_state(reference)]

    # Validation cells with unrelated expression and labels change nothing that is fitted.
    other_val = _build(kind)
    other_val.fit(train, _scrambled(val, seed=1))
    for expected, found in zip(state, _preprocessing_state(other_val), strict=True):
        np.testing.assert_array_equal(expected, found)

    # Predicting test cells changes nothing that is fitted either.
    reference.predict_proba(_scrambled(test, seed=2))
    for expected, found in zip(state, _preprocessing_state(reference), strict=True):
        np.testing.assert_array_equal(expected, found)

    # The comparison can fail: different training cells give a different fit.
    other_train = _build(kind)
    other_train.fit(_scrambled(train, seed=3), val)
    assert not np.array_equal(state[0], _preprocessing_state(other_train)[0])


@pytest.mark.parametrize("kind", KINDS)
def test_fitting_steps_see_exactly_the_training_cells(
    kind: str, adata: AnnData, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, val, test = _sides(adata)
    fitted_on: list[list[str]] = []
    pca_rows: list[int] = []
    original_fit = ExpressionPreprocessor.fit
    original_pca = PCA.fit_transform

    def spy_fit(self: ExpressionPreprocessor, cells: AnnData) -> ExpressionPreprocessor:
        fitted_on.append(list(cells.obs_names))
        return original_fit(self, cells)

    def spy_pca(self: PCA, X: Any, y: Any = None) -> Any:
        pca_rows.append(X.shape[0])
        return original_pca(self, X, y)

    monkeypatch.setattr(ExpressionPreprocessor, "fit", spy_fit)
    monkeypatch.setattr(PCA, "fit_transform", spy_pca)
    model = _build(kind)
    model.fit(train, val)
    model.predict_proba(test)

    assert fitted_on == [list(train.obs_names)]
    assert pca_rows == ([train.n_obs] if kind == "pca_knn" else [])


@pytest.mark.parametrize("kind", KINDS)
def test_a_cells_prediction_does_not_depend_on_the_other_test_cells(
    kind: str, adata: AnnData
) -> None:
    train, val, test = _sides(adata)
    model = _build(kind)
    model.fit(train, val)
    together = model.predict_proba(test[:20].copy())
    np.testing.assert_allclose(model.predict_proba(test[7:8].copy()), together[7:8], atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_gives_the_same_predictions(kind: str, adata: AnnData) -> None:
    train, val, test = _sides(adata)
    first, second = _build(kind, seed=3), _build(kind, seed=3)
    first.fit(train, val)
    second.fit(train, val)
    np.testing.assert_allclose(first.predict_proba(test), second.predict_proba(test), atol=1e-12)
    assert first.selected_params_ == second.selected_params_


@pytest.mark.parametrize("kind", KINDS)
def test_few_shot_fit_runs_without_validation_on_five_cells_per_class(
    kind: str, adata: AnnData
) -> None:
    train, _, test = _sides(adata)
    few = train[train.obs.groupby(LABEL_COL, observed=True).head(5).index].copy()
    assert few.n_obs == 25
    candidate = _build(kind).candidates[-1]
    model = _build(kind, params=single_candidate_params(PARAMS[kind], candidate))
    model.fit(few, None)

    assert model.selected_params_ == candidate
    assert model.selection_ == []
    proba = model.predict_proba(test)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert macro_f1_on(test.obs[LABEL_COL].astype(str).tolist(), model.predict(test)) > 0.5


@pytest.mark.parametrize("kind", KINDS)
def test_the_full_grid_refuses_a_fit_without_validation(kind: str, adata: AnnData) -> None:
    with pytest.raises(ValueError, match="need a validation set"):
        _build(kind).fit(_sides(adata)[0], None)


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="invalid parameters for LogisticRegressionModel"):
        _build("lr", params={**PARAMS["lr"], "n_top_genes": 0})
    with pytest.raises(ValueError, match="invalid parameters for PcaKnnModel"):
        _build("pca_knn", params={**PARAMS["pca_knn"], "unknown": 1})
    with pytest.raises(ValueError, match="grid must name exactly"):
        _build("mlp", params={**PARAMS["mlp"], "grid": {"alpha": [0.1]}})


WEIGHTED = ["lightgbm", "lr", "mlp"]


def _one(kind: str, **candidate: Any) -> dict[str, Any]:
    first = {name: values[0] for name, values in PARAMS[kind]["grid"].items()}
    return single_candidate_params(PARAMS[kind], {**first, **candidate})


@pytest.mark.parametrize("kind", WEIGHTED)
def test_class_weight_is_a_grid_choice_and_changes_the_fit(kind: str, adata: AnnData) -> None:
    train, _, test = _sides(adata)
    assert PARAMS[kind]["grid"]["class_weight"] == [None, "balanced"]
    plain = _build(kind, params=_one(kind, class_weight=None))
    balanced = _build(kind, params=_one(kind, class_weight="balanced"))
    plain.fit(train, None)
    balanced.fit(train, None)

    assert balanced.selected_params_["class_weight"] == "balanced"
    assert plain.selected_params_["class_weight"] is None
    # The training classes are imbalanced, so weighting must move the probabilities.
    assert train.obs[LABEL_COL].value_counts().max() > 2 * train.obs[LABEL_COL].value_counts().min()
    assert np.abs(plain.predict_proba(test) - balanced.predict_proba(test)).max() > 1e-4

    with pytest.raises(ValueError, match="class_weight must be null or 'balanced', found 'heavy'"):
        _build(kind, params=_one(kind, class_weight="heavy")).fit(train, None)


def test_mlp_balanced_weighting_is_the_hand_computed_per_cell_loss_weight(
    adata: AnnData, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sklearn.neural_network import MLPClassifier

    train, _, _ = _sides(adata)
    seen: list[Any] = []
    original = MLPClassifier.fit

    def spy(self: Any, X: Any, y: Any, sample_weight: Any = None) -> Any:
        seen.append(sample_weight)
        return original(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(MLPClassifier, "fit", spy)
    _build("mlp", params=_one("mlp", class_weight=None)).fit(train, None)
    _build("mlp", params=_one("mlp", class_weight="balanced")).fit(train, None)

    labels = train.obs[LABEL_COL].astype(str)
    counts = labels.value_counts()
    expected = [train.n_obs / (len(counts) * counts[label]) for label in labels]
    assert seen[0] is None
    np.testing.assert_allclose(seen[1], expected)


def test_logistic_regression_records_whether_each_fit_hit_its_iteration_cap(
    adata: AnnData,
) -> None:
    train, val, _ = _sides(adata)
    model = _build("lr", params={**PARAMS["lr"], "max_iter_saga": 3})
    model.fit(train, val)

    by_solver = {row["solver"]: row for row in model.selection_}
    assert set(by_solver) == {"lbfgs", "saga"}
    assert by_solver["saga"]["hit_iteration_cap"] is True
    assert (by_solver["saga"]["n_iter"], by_solver["saga"]["max_iter"]) == (3, 3)
    assert by_solver["lbfgs"]["hit_iteration_cap"] is False
    assert by_solver["lbfgs"]["n_iter"] < by_solver["lbfgs"]["max_iter"] == 200
    assert model.fit_info_["selected_fit"]["solver"] in by_solver


def test_pca_rank_rule_matches_hand_computed_cases() -> None:
    from scfm_bench.models.knn import pca_rank

    # Full data: the configured rank, capped by cells - 1 and by genes.
    assert pca_rank(50, 6597, 2000, None) == 50
    assert pca_rank(50, 30, 2000, None) == 29
    assert pca_rank(50, 6597, 20, None) == 20
    # Few-shot: also at most cells // 5.
    assert pca_rank(50, 50, 2000, 5) == 10
    assert pca_rank(50, 100, 2000, 5) == 20
    assert pca_rank(50, 250, 2000, 5) == 50
    assert pca_rank(50, 922, 2000, 5) == 50
    assert pca_rank(50, 4, 2000, 5) == 1


def test_knn_few_shot_rules_apply_only_in_few_shot_runs(adata: AnnData) -> None:
    train, val, test = _sides(adata)
    few = train[train.obs.groupby(LABEL_COL, observed=True).head(5).index].copy()
    params = single_candidate_params(
        {**PARAMS["pca_knn"], "n_components": 50}, {"n_neighbors": 15, "weights": "distance"}
    )

    few_shot = _build("pca_knn", params=params)
    few_shot.few_shot_k = 5
    few_shot.fit(few, None)
    # 25 cells: rank 25 // 5 = 5, neighbours min(15, 5) = 5.
    assert few_shot.fit_info_["pca_rank"] == 5
    assert few_shot.pca.n_components_ == 5  # type: ignore[attr-defined]
    assert few_shot.fit_info_["selected_fit"] == {"n_neighbors_used": 5}

    # The same cells without the few-shot flag keep the full-data behaviour.
    plain = _build("pca_knn", params=params)
    plain.fit(few, None)
    assert plain.fit_info_["pca_rank"] == 24
    assert plain.fit_info_["selected_fit"] == {"n_neighbors_used": 15}

    full = _build("pca_knn", params={**PARAMS["pca_knn"], "n_components": 50})
    full.fit(train, val)
    assert full.fit_info_["pca_rank"] == 50
    assert (
        full.fit_info_["selected_fit"]["n_neighbors_used"] == full.selected_params_["n_neighbors"]
    )
    assert macro_f1_on(test.obs[LABEL_COL].astype(str).tolist(), few_shot.predict(test)) > 0.5
