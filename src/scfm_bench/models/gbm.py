"""B4: LightGBM on log1p CP10k highly variable genes (unscaled; trees ignore scale).

LightGBM is imported on first fit, not at module import: on macOS its OpenMP runtime and
the one bundled with PyTorch crash the process when both are loaded (docs/DECISIONS.md,
Stage 4). A process that fits B4 must not also fit B5.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from anndata import AnnData
from pydantic import Field

from scfm_bench.models.base import FloatArray
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.selection import (
    Estimator,
    GridParams,
    GridSearchModel,
    check_class_weight,
)


class GbmParams(GridParams):
    n_top_genes: int = Field(gt=0)
    # Fixed number of boosting rounds: no early stopping on validation data.
    n_estimators: int = Field(gt=0)
    min_child_samples: int = Field(gt=0)
    colsample_bytree: float = Field(gt=0, le=1)
    n_jobs: int


class LightGbmModel(GridSearchModel):
    """Grid over the learning rate, the number of leaves and class weighting."""

    params_model = GbmParams
    grid_keys = frozenset({"learning_rate", "num_leaves", "class_weight"})
    settings: GbmParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.preprocessor = ExpressionPreprocessor(self.settings.n_top_genes, scale=False).fit(
            train
        )
        return self.preprocessor.transform(train)  # type: ignore[return-value]

    def _features(self, adata: AnnData) -> FloatArray:
        return self.preprocessor.transform(adata)  # type: ignore[return-value]

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=self.settings.n_estimators,
            learning_rate=float(candidate["learning_rate"]),
            num_leaves=int(candidate["num_leaves"]),
            min_child_samples=self.settings.min_child_samples,
            colsample_bytree=self.settings.colsample_bytree,
            class_weight=check_class_weight(candidate["class_weight"]),
            random_state=self.seed,
            n_jobs=self.settings.n_jobs,
            verbose=-1,
        )
        model.fit(X, np.asarray(y, dtype=str))
        return model
