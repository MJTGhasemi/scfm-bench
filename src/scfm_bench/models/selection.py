"""Shared machinery of the baselines: a hyperparameter grid selected on validation macro-F1.

A model's `params` hold fixed settings plus `grid`, a mapping from hyperparameter name to
candidate values. With more than one candidate, `fit` needs a labelled validation set and
keeps the candidate with the highest validation macro-F1 (the first one on a tie). With a
single candidate nothing is selected and no validation set is used: that is how few-shot
runs work, with the candidate taken from the full-data run.
"""

from __future__ import annotations

import itertools
import logging
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from anndata import AnnData
from pydantic import Field, ValidationError, field_validator

from scfm_bench.config import Strict
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.eval import metrics
from scfm_bench.models.base import CellTypeModel, FloatArray

logger = logging.getLogger(__name__)


class GridParams(Strict):
    """Base of every baseline's parameters: the grid, validated to be non-empty lists."""

    grid: dict[str, list[Any]] = Field(default_factory=dict)

    @field_validator("grid")
    @classmethod
    def _non_empty(cls, grid: dict[str, list[Any]]) -> dict[str, list[Any]]:
        empty = sorted(name for name, values in grid.items() if not values)
        if empty:
            raise ValueError(f"grid entries need at least one value, found none for {empty}")
        return grid


# A fitted scikit-learn style classifier: `classes_` and `predict_proba`. These libraries
# ship no type information, so the alias is Any.
Estimator = Any


def expand_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the grid's values, in the order the grid lists them."""
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]


def single_candidate_params(
    params: Mapping[str, Any], selected: Mapping[str, Any]
) -> dict[str, Any]:
    """`params` with the grid replaced by the one candidate `selected`.

    Raises:
        ValueError: if `selected` does not name exactly the grid's hyperparameters.
    """
    grid = params.get("grid", {})
    if set(selected) != set(grid):
        raise ValueError(
            f"selected hyperparameters {sorted(selected)} do not match the grid {sorted(grid)}"
        )
    return {**params, "grid": {name: [selected[name]] for name in grid}}


CLASS_WEIGHTS = (None, "balanced")


def check_class_weight(value: Any) -> str | None:
    """Validate a `class_weight` grid value: None (unweighted) or "balanced".

    "balanced" weights each training cell by n_cells / (n_classes x cells of its class),
    scikit-learn's definition.

    Raises:
        ValueError: on any other value.
    """
    if value not in CLASS_WEIGHTS:
        raise ValueError(f"class_weight must be null or 'balanced', found {value!r}")
    return None if value is None else str(value)


def macro_f1_on(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Macro-F1 over the classes that occur in `y_true`: the scorer's rule, applied to val."""
    labels, true, pred = metrics.encode_labels(y_true, y_pred)
    present = np.array(sorted({labels.index(v) for v in set(y_true)}), dtype=np.int64)
    return metrics.macro_f1(metrics.confusion_matrix(true, pred, len(labels)), present)


def normalized_proba(proba: Any) -> FloatArray:
    """Probabilities as float64 with rows renormalised against float32 rounding."""
    out = np.asarray(proba, dtype=np.float64)
    return np.asarray(out / out.sum(axis=1, keepdims=True), dtype=np.float64)


class GridSearchModel(CellTypeModel):
    """Features fitted on training cells, then one estimator per grid candidate."""

    params_model: ClassVar[type[GridParams]]
    grid_keys: ClassVar[frozenset[str]]

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        super().__init__(params, seed)
        try:
            self.settings = self.params_model.model_validate(dict(params))
        except ValidationError as exc:
            raise ValueError(f"invalid parameters for {type(self).__name__}:\n{exc}") from exc
        if set(self.settings.grid) != set(self.grid_keys):
            raise ValueError(
                f"{type(self).__name__}: grid must name exactly {sorted(self.grid_keys)}, "
                f"found {sorted(self.settings.grid)}"
            )
        self.candidates = expand_grid(self.settings.grid)
        self._estimator: Estimator | None = None

    @abstractmethod
    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        """Fit the feature pipeline and return the features of `train`."""

    @abstractmethod
    def _features(self, adata: AnnData) -> FloatArray:
        """Features of `adata` from the fitted pipeline. Fits nothing."""

    @abstractmethod
    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        """Fit one classifier with the candidate's hyperparameters."""

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        """Facts about one fitted classifier worth recording (for example convergence)."""
        return {}

    def fit(
        self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
    ) -> None:
        """Fit features on training cells, then select a candidate on validation macro-F1.

        Raises:
            ValueError: if the grid has several candidates and `val` is missing, or if
                `unlabelled` is given to a model that does not use it.
        """
        if unlabelled is not None and not self.uses_unlabelled:
            raise ValueError(f"{type(self).__name__} trains on labelled cells only")
        if len(self.candidates) > 1 and val is None:
            raise ValueError(
                f"{type(self).__name__}: {len(self.candidates)} candidates need a validation "
                "set; a run without validation labels must be given one candidate"
            )
        y = train.obs[LABEL_COL].astype(str).tolist()
        X = self._fit_features(train, unlabelled)
        self.selection_ = []
        if len(self.candidates) == 1:
            best, self._estimator = (
                self.candidates[0],
                self._fit_estimator(X, y, self.candidates[0]),
            )
        else:
            assert val is not None
            X_val = self._features(val)
            y_val = val.obs[LABEL_COL].astype(str).tolist()
            best, best_score = self.candidates[0], -1.0
            for candidate in self.candidates:
                estimator = self._fit_estimator(X, y, candidate)
                classes = [str(c) for c in estimator.classes_]
                predicted = [
                    classes[j] for j in np.asarray(estimator.predict_proba(X_val)).argmax(axis=1)
                ]
                score = macro_f1_on(y_val, predicted)
                self.selection_.append(
                    {"params": candidate, "val_macro_f1": score, **self._fit_diagnostics(estimator)}
                )
                logger.info("%s %s: val macro-F1 %.4f", type(self).__name__, candidate, score)
                if score > best_score:
                    best, best_score, self._estimator = candidate, score, estimator
        self.selected_params_ = dict(best)
        diagnostics = self._fit_diagnostics(self._require_estimator())
        if diagnostics:
            self.fit_info_ = {**self.fit_info_, "selected_fit": diagnostics}
        self.classes_ = [str(c) for c in self._require_estimator().classes_]

    def _require_estimator(self) -> Estimator:
        if self._estimator is None:
            raise RuntimeError(f"{type(self).__name__}.predict_proba called before fit")
        return self._estimator

    def predict_proba(self, adata: AnnData) -> FloatArray:
        estimator = self._require_estimator()
        return normalized_proba(estimator.predict_proba(self._features(adata)))
