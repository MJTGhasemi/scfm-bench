"""B2: PCA on scaled log1p CP10k highly variable genes, then k nearest neighbours."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from anndata import AnnData
from pydantic import Field
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from scfm_bench.config import Strict
from scfm_bench.models.base import FloatArray
from scfm_bench.models.preprocess import ExpressionPreprocessor
from scfm_bench.models.selection import Estimator, GridParams, GridSearchModel


class FewShotNote(Strict):
    """A footnote the tables attach to this model's few-shot rows on one dataset."""

    dataset: str = Field(min_length=1)
    text: str = Field(min_length=1)


class KnnParams(GridParams):
    n_top_genes: int = Field(gt=0)
    n_components: int = Field(gt=0)
    # Few-shot runs only (docs/DECISIONS.md, Stage 4 amendments): the PCA rank is at most
    # training cells // this, and the number of neighbours is at most k.
    few_shot_cells_per_component: int = Field(gt=0)
    few_shot_note: FewShotNote | None = None


def pca_rank(n_components: int, n_cells: int, n_genes: int, cells_per_component: int | None) -> int:
    """The PCA rank: `n_components`, capped by the data and, in few-shot runs, by a fixed rule.

    Always at most `n_cells - 1` and `n_genes`. With `cells_per_component` set (few-shot
    runs) also at most `n_cells // cells_per_component`. Never below 1.
    """
    rank = min(n_components, n_cells - 1, n_genes)
    if cells_per_component is not None:
        rank = min(rank, n_cells // cells_per_component)
    return max(rank, 1)


class PcaKnnModel(GridSearchModel):
    """Grid over the number of neighbours and their weighting.

    Full-data runs use the selected number of neighbours and rank `n_components`. Few-shot
    runs apply two fixed rules that use no label beyond the training cells:
    neighbours = min(selected value, k) and rank = min(n_components, training cells // 5).
    """

    params_model = KnnParams
    grid_keys = frozenset({"n_neighbors", "weights"})
    settings: KnnParams

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.preprocessor = ExpressionPreprocessor(self.settings.n_top_genes, scale=True).fit(train)
        X = self.preprocessor.transform(train)
        per_component = (
            None if self.few_shot_k is None else self.settings.few_shot_cells_per_component
        )
        rank = pca_rank(self.settings.n_components, X.shape[0], X.shape[1], per_component)
        self.pca = PCA(n_components=rank, random_state=self.seed)
        self.fit_info_ = {**self.fit_info_, "pca_rank": rank}
        return np.asarray(self.pca.fit_transform(X), dtype=np.float64)

    def _features(self, adata: AnnData) -> FloatArray:
        return np.asarray(self.pca.transform(self.preprocessor.transform(adata)), dtype=np.float64)

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        neighbours = min(int(candidate["n_neighbors"]), X.shape[0])
        if self.few_shot_k is not None:
            neighbours = min(neighbours, self.few_shot_k)
        model = KNeighborsClassifier(n_neighbors=neighbours, weights=str(candidate["weights"]))
        model.fit(X, list(y))
        return model

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return {"n_neighbors_used": int(estimator.n_neighbors)}
