from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from anndata import AnnData
from sklearn import metrics as sk

from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.base import FloatArray
from scfm_bench.models.selection import (
    GridParams,
    GridSearchModel,
    expand_grid,
    macro_f1_on,
    single_candidate_params,
)


class _Oracle:
    """Predicts the true class with probability `skill`, else the next class."""

    def __init__(self, classes: list[str], skill: float) -> None:
        self.classes_ = np.array(classes)
        self.skill = skill

    def predict_proba(self, X: FloatArray) -> FloatArray:
        proba = np.zeros((X.shape[0], len(self.classes_)))
        truth = X[:, 0].astype(int)
        wrong = np.arange(X.shape[0]) >= self.skill * X.shape[0]
        proba[np.arange(X.shape[0]), np.where(wrong, (truth + 1) % len(self.classes_), truth)] = 1
        return proba


class _OracleModel(GridSearchModel):
    """Features are the true class code, so a candidate's skill sets its validation score."""

    params_model = GridParams
    grid_keys = frozenset({"skill"})

    def __init__(self, params: dict[str, Any], seed: int = 0) -> None:
        super().__init__(params, seed)
        self.fitted: list[dict[str, Any]] = []

    def _code(self, adata: AnnData) -> FloatArray:
        codes = [sorted(self.all_classes).index(c) for c in adata.obs["truth"]]
        return np.array(codes, dtype=np.float64)[:, None]

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.all_classes = set(train.obs[LABEL_COL])
        return self._code(train)

    def _features(self, adata: AnnData) -> FloatArray:
        return self._code(adata)

    def _fit_estimator(self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]) -> Any:
        self.fitted.append(candidate)
        return _Oracle(sorted(set(y)), candidate["skill"])


def _cells(adata: AnnData) -> AnnData:
    out = adata.copy()
    out.obs["truth"] = out.obs[LABEL_COL].astype(str)
    return out


def test_expand_grid_lists_every_combination_in_grid_order() -> None:
    assert expand_grid({"a": [1, 2], "b": ["x", "y"]}) == [
        {"a": 1, "b": "x"},
        {"a": 1, "b": "y"},
        {"a": 2, "b": "x"},
        {"a": 2, "b": "y"},
    ]
    assert expand_grid({}) == [{}]


def test_macro_f1_on_matches_scikit_learn_over_the_true_classes() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.choice(["a", "b", "c"], size=200).tolist()
    y_pred = rng.choice(["a", "b", "c", "d"], size=200).tolist()
    expected = sk.f1_score(y_true, y_pred, labels=["a", "b", "c"], average="macro")
    assert macro_f1_on(y_true, y_pred) == pytest.approx(expected)


def test_the_candidate_with_the_best_validation_macro_f1_is_kept(adata: AnnData) -> None:
    train, val = _cells(adata[:300]), _cells(adata[300:400])
    model = _OracleModel({"grid": {"skill": [0.5, 0.9, 0.7]}})
    model.fit(train, val)

    assert model.selected_params_ == {"skill": 0.9}
    assert [row["params"]["skill"] for row in model.selection_] == [0.5, 0.9, 0.7]
    scores = [row["val_macro_f1"] for row in model.selection_]
    assert scores[1] == max(scores)
    predicted = model.predict(val)
    assert macro_f1_on(val.obs[LABEL_COL].astype(str).tolist(), predicted) == pytest.approx(
        scores[1]
    )


def test_a_tie_keeps_the_first_candidate(adata: AnnData) -> None:
    model = _OracleModel({"grid": {"skill": [0.8, 0.8]}})
    model.fit(_cells(adata[:300]), _cells(adata[300:400]))
    assert model.selection_[0]["val_macro_f1"] == model.selection_[1]["val_macro_f1"]
    assert model._estimator is not None
    assert len(model.fitted) == 2
    assert model.selected_params_ == {"skill": 0.8}


def test_several_candidates_without_validation_are_refused(adata: AnnData) -> None:
    model = _OracleModel({"grid": {"skill": [0.5, 0.9]}})
    with pytest.raises(ValueError, match="2 candidates need a validation set"):
        model.fit(_cells(adata[:300]), None)


def test_one_candidate_needs_no_validation_and_selects_nothing(adata: AnnData) -> None:
    model = _OracleModel({"grid": {"skill": [0.9]}})
    model.fit(_cells(adata[:300]), None)
    assert model.selected_params_ == {"skill": 0.9}
    assert model.selection_ == []


def test_a_supervised_model_refuses_unlabelled_cells(adata: AnnData) -> None:
    model = _OracleModel({"grid": {"skill": [0.9]}})
    with pytest.raises(ValueError, match="labelled cells only"):
        model.fit(_cells(adata[:300]), None, _cells(adata[:300]))


def test_grid_must_name_exactly_the_models_hyperparameters() -> None:
    with pytest.raises(ValueError, match=r"grid must name exactly \['skill'\]"):
        _OracleModel({"grid": {"skill": [0.5], "other": [1]}})
    with pytest.raises(ValueError, match="at least one value"):
        _OracleModel({"grid": {"skill": []}})


def test_single_candidate_params_replaces_the_grid() -> None:
    params = {"fixed": 3, "grid": {"a": [1, 2], "b": [5, 6]}}
    assert single_candidate_params(params, {"a": 2, "b": 5}) == {
        "fixed": 3,
        "grid": {"a": [2], "b": [5]},
    }
    with pytest.raises(ValueError, match="do not match the grid"):
        single_candidate_params(params, {"a": 2})
