"""The interface every benchmarked model implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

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

    Class flags read by the runner:
      supports_few_shot  False for a model that only runs on full training data (B0).
      uses_unlabelled    True for a semi-supervised model. Only such a model is handed
                         the unlabelled training pool in a few-shot run.
      regimes            the regimes (config `regime`) the model implements; the runner
                         refuses any other.
      uses_gpu           True for a model that runs on the GPU; the runner then records
                         device, peak memory, GPU-hours and cost in run.json.
    After `fit`, `selected_params_` holds the hyperparameters in use, `selection_` the
    validation score of every candidate tried, and `fit_info_` free-form facts about the
    fit (for example whether a cache was hit).
    """

    supports_few_shot: ClassVar[bool] = True
    uses_unlabelled: ClassVar[bool] = False
    regimes: ClassVar[frozenset[str]] = frozenset({"scratch"})
    uses_gpu: ClassVar[bool] = False

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        self.params = dict(params)
        self.seed = seed
        self.classes_: list[str] = []
        self.selected_params_: dict[str, Any] = {}
        self.selection_: list[dict[str, Any]] = []
        self.fit_info_: dict[str, Any] = {}
        # Set by the runner for a few-shot run: the labelled cells per class. None at
        # full data. A model may use it for fixed, label-free few-shot rules.
        self.few_shot_k: int | None = None

    @abstractmethod
    def fit(
        self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
    ) -> None:
        """Train on labelled `train` cells and set `classes_`.

        `val` (labelled) may be used for model selection only; it is None in few-shot
        runs. `unlabelled` (no label column) is the training pool a semi-supervised model
        may learn a representation from; it is None for every other model and run.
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
