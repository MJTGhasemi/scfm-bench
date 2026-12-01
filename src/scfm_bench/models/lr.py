"""B1: multinomial logistic regression, L1 or L2, on scaled log1p CP10k highly variable genes."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

from anndata import AnnData
from pydantic import Field
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from scfm_bench.models.base import FloatArray
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.selection import (
    Estimator,
    GridParams,
    GridSearchModel,
    check_class_weight,
)


class LrParams(GridParams):
    n_top_genes: int = Field(gt=0)
    # Iteration caps: lbfgs for the L2 penalty, saga for any L1 share.
    max_iter_lbfgs: int = Field(gt=0)
    max_iter_saga: int = Field(gt=0)


def fit_logistic(
    X: FloatArray,
    y: Sequence[str],
    *,
    l1_ratio: float,
    C: float,
    max_iter: int,
    seed: int,
    class_weight: str | None = None,
) -> LogisticRegression:
    """Multinomial logistic regression; lbfgs when the penalty is pure L2, saga otherwise.

    Training length is capped by `max_iter`. Reaching the cap is expected for saga and is
    not an error, so the convergence warning is silenced.
    """
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    model = LogisticRegression(
        C=C,
        l1_ratio=l1_ratio,
        solver=solver,
        max_iter=max_iter,
        random_state=seed,
        class_weight=class_weight,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, list(y))
    return model


def logistic_diagnostics(model: LogisticRegression) -> dict[str, Any]:
    """Whether a fitted logistic regression stopped at its iteration cap."""
    n_iter = int(max(model.n_iter_))
    return {
        "solver": str(model.solver),
        "n_iter": n_iter,
        "max_iter": int(model.max_iter),
        "hit_iteration_cap": n_iter >= int(model.max_iter),
    }


class LogisticRegressionModel(GridSearchModel):
    """Grid over the penalty (`l1_ratio` 0 = L2, 1 = L1), its strength `C`, and class weighting."""

    params_model = LrParams
    grid_keys = frozenset({"l1_ratio", "C", "class_weight"})
    settings: LrParams

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return logistic_diagnostics(estimator)

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.preprocessor = ExpressionPreprocessor(self.settings.n_top_genes, scale=True).fit(train)
        return self.preprocessor.transform(train)  # type: ignore[return-value]

    def _features(self, adata: AnnData) -> FloatArray:
        return self.preprocessor.transform(adata)  # type: ignore[return-value]

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        l1_ratio = float(candidate["l1_ratio"])
        cap = self.settings.max_iter_lbfgs if l1_ratio == 0 else self.settings.max_iter_saga
        return fit_logistic(
            X,
            y,
            l1_ratio=l1_ratio,
            C=float(candidate["C"]),
            max_iter=cap,
            seed=self.seed,
            class_weight=check_class_weight(candidate["class_weight"]),
        )
