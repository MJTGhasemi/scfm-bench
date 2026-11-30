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
from scfm_bench.models.selection import Estimator, GridParams, GridSearchModel


class LrParams(GridParams):
    n_top_genes: int = Field(gt=0)
    # Iteration caps: lbfgs for the L2 penalty, saga for any L1 share.
    max_iter_lbfgs: int = Field(gt=0)
    max_iter_saga: int = Field(gt=0)


def fit_logistic(
    X: FloatArray, y: Sequence[str], *, l1_ratio: float, C: float, max_iter: int, seed: int
) -> LogisticRegression:
    """Multinomial logistic regression; lbfgs when the penalty is pure L2, saga otherwise.

    Training length is capped by `max_iter`. Reaching the cap is expected for saga and is
    not an error, so the convergence warning is silenced.
    """
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    model = LogisticRegression(
        C=C, l1_ratio=l1_ratio, solver=solver, max_iter=max_iter, random_state=seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, list(y))
    return model


class LogisticRegressionModel(GridSearchModel):
    """Grid over the penalty (`l1_ratio` 0 = L2, 1 = L1) and its strength `C`."""

    params_model = LrParams
    grid_keys = frozenset({"l1_ratio", "C"})
    settings: LrParams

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
            X, y, l1_ratio=l1_ratio, C=float(candidate["C"]), max_iter=cap, seed=self.seed
        )
