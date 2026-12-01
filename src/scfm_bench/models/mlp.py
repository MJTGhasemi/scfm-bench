"""B3: a two-hidden-layer MLP on scaled log1p CP10k highly variable genes."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

from anndata import AnnData
from pydantic import Field
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from scfm_bench.models.base import FloatArray
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.selection import (
    Estimator,
    GridParams,
    GridSearchModel,
    check_class_weight,
)


class MlpParams(GridParams):
    n_top_genes: int = Field(gt=0)
    hidden_layer_sizes: tuple[int, int]
    batch_size: int = Field(gt=0)
    # Training length is a fixed number of gradient steps, at every training-set size.
    n_steps: int = Field(gt=0)


class MlpModel(GridSearchModel):
    """Grid over the learning rate, the L2 penalty and class weighting. No early stopping.

    `MLPClassifier` has no `class_weight` argument, so "balanced" is applied as per-cell
    loss weights with the same definition (`compute_sample_weight("balanced", y)`).

    The number of gradient steps is fixed by `n_steps`, so training length does not depend
    on validation data; the epoch count is derived from it.
    """

    params_model = MlpParams
    grid_keys = frozenset({"learning_rate_init", "alpha", "class_weight"})
    settings: MlpParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.preprocessor = ExpressionPreprocessor(self.settings.n_top_genes, scale=True).fit(train)
        return self.preprocessor.transform(train)  # type: ignore[return-value]

    def _features(self, adata: AnnData) -> FloatArray:
        return self.preprocessor.transform(adata)  # type: ignore[return-value]

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        batch = min(self.settings.batch_size, X.shape[0])
        epochs = math.ceil(self.settings.n_steps / math.ceil(X.shape[0] / batch))
        model = MLPClassifier(
            hidden_layer_sizes=self.settings.hidden_layer_sizes,
            learning_rate_init=float(candidate["learning_rate_init"]),
            alpha=float(candidate["alpha"]),
            batch_size=batch,
            max_iter=epochs,
            tol=0.0,
            n_iter_no_change=epochs + 1,
            random_state=self.seed,
        )
        with warnings.catch_warnings():
            # Stopping at the epoch cap is the design, not a failure to converge.
            warnings.simplefilter("ignore", ConvergenceWarning)
            balanced = check_class_weight(candidate["class_weight"]) is not None
            weights = compute_sample_weight("balanced", list(y)) if balanced else None
            model.fit(X, list(y), sample_weight=weights)
        return model
