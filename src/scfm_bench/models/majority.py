"""B0: predict the training class frequencies for every cell."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from anndata import AnnData

from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.base import CellTypeModel, FloatArray


class MajorityClassModel(CellTypeModel):
    """Ignores expression. The predicted label is the most frequent training class.

    Full training data only: on a k-per-class subset every class ties.
    """

    supports_few_shot: ClassVar[bool] = False

    def fit(
        self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
    ) -> None:
        counts = train.obs[LABEL_COL].astype(str).value_counts()
        # Sorted by name so that ties resolve the same way on every run.
        self.classes_ = sorted(counts.index)
        self._priors = np.array([counts[c] for c in self.classes_], dtype=np.float64) / counts.sum()

    def predict_proba(self, adata: AnnData) -> FloatArray:
        if not self.classes_:
            raise RuntimeError("MajorityClassModel.predict_proba called before fit")
        return np.tile(self._priors, (adata.n_obs, 1))
