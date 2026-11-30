"""The interface every benchmarked model implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
from anndata import AnnData

FloatArray = npt.NDArray[np.float64]


class CellTypeModel(ABC):
    """A cell-type classifier with a uniform fit/predict/embed surface.

    Inputs follow the common schema (`data/schema.py`): raw counts in
    `layers["counts"]`, gene symbols and Ensembl IDs in `var`. Each model does its own
    preprocessing inside `fit`, on the cells it is given, so nothing is fitted on
    validation or test cells. The runner removes the label column before `predict_proba`.
    """

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        self.params = dict(params)
        self.seed = seed
        self.classes_: list[str] = []

    @abstractmethod
    def fit(self, train: AnnData, val: AnnData | None = None) -> None:
        """Train on labelled `train` cells and set `classes_`.

        `val` (labelled) may be used for model selection and early stopping only.
        """

    @abstractmethod
    def predict_proba(self, adata: AnnData) -> FloatArray:
        """Return class probabilities of shape (n_cells, len(classes_)).

        Row i belongs to `adata.obs_names[i]`; column j to `classes_[j]`; rows sum to 1.
        """

    def predict(self, adata: AnnData) -> list[str]:
        """Return the most probable class per cell (first class wins ties).

        Raises:
            ValueError: if `predict_proba` returns the wrong shape.
        """
        proba = self.predict_proba(adata)
        expected = (adata.n_obs, len(self.classes_))
        if proba.shape != expected:
            raise ValueError(f"predict_proba returned shape {proba.shape}, expected {expected}")
        return [self.classes_[j] for j in proba.argmax(axis=1)]

    def embed(self, adata: AnnData) -> FloatArray:
        """Return one embedding row per cell. Models without embeddings do not override this.

        Raises:
            NotImplementedError: always, unless overridden.
        """
        raise NotImplementedError(f"{type(self).__name__} does not produce embeddings")
