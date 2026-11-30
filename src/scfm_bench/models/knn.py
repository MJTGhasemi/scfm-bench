"""B2: PCA on scaled log1p CP10k highly variable genes, then k nearest neighbours."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from anndata import AnnData
from pydantic import Field
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from scfm_bench.models.base import FloatArray
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.selection import Estimator, GridParams, GridSearchModel


class KnnParams(GridParams):
    n_top_genes: int = Field(gt=0)
    n_components: int = Field(gt=0)


class PcaKnnModel(GridSearchModel):
    """Grid over the number of neighbours and their weighting.

    With few training cells the PCA rank and the number of neighbours are capped by the
    number of cells available.
    """

    params_model = KnnParams
    grid_keys = frozenset({"n_neighbors", "weights"})
    settings: KnnParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.preprocessor = ExpressionPreprocessor(self.settings.n_top_genes, scale=True).fit(train)
        X = self.preprocessor.transform(train)
        rank = min(self.settings.n_components, X.shape[0] - 1, X.shape[1])
        self.pca = PCA(n_components=rank, random_state=self.seed)
        return np.asarray(self.pca.fit_transform(X), dtype=np.float64)

    def _features(self, adata: AnnData) -> FloatArray:
        return np.asarray(self.pca.transform(self.preprocessor.transform(adata)), dtype=np.float64)

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        neighbours = min(int(candidate["n_neighbors"]), X.shape[0])
        model = KNeighborsClassifier(n_neighbors=neighbours, weights=str(candidate["weights"]))
        model.fit(X, list(y))
        return model
