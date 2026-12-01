"""B5: scVI latent space (raw counts of highly variable genes) + logistic regression.

scVI is unsupervised. In a full-data run it is trained on the training cells; in a
few-shot run it is trained on the whole unlabelled training pool and only the logistic
regression sees the k labelled cells, which makes the few-shot B5 semi-supervised. Both
cases train the same scVI model for a given dataset, split and seed, so it is cached on
disk together with the latent vectors it produced.

scvi-tools is an optional dependency (`uv sync --extra scvi`), imported on first use.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from anndata import AnnData
from pydantic import Field

from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.models.base import FloatArray
from scfm_bench.models.lr import fit_logistic, logistic_diagnostics
from scfm_bench.models.preprocess import log_normalize, select_hvgs
from scfm_bench.models.scvi_cache import LatentCache, cache_key
from scfm_bench.models.selection import Estimator, GridParams, GridSearchModel

logger = logging.getLogger(__name__)


class ScviLrParams(GridParams):
    n_top_genes: int = Field(gt=0)
    target_sum: float = Field(gt=0)
    n_latent: int = Field(gt=0)
    n_hidden: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    # null = the scvi-tools heuristic, which depends only on the number of training cells.
    max_epochs: int | None = Field(gt=0)
    batch_size: int = Field(gt=0)
    accelerator: str
    max_iter_lbfgs: int = Field(gt=0)
    cache_dir: Path


class ScviLrModel(GridSearchModel):
    """Grid over the strength `C` of the L2 logistic regression head. scVI is not tuned."""

    params_model = ScviLrParams
    grid_keys = frozenset({"C"})
    uses_unlabelled: ClassVar[bool] = True
    settings: ScviLrParams

    def __init__(self, params: Mapping[str, Any], seed: int) -> None:
        super().__init__(params, seed)
        self.genes: list[str] = []
        # The trained scVI model; None until trained, or until loaded from the cache.
        self._scvi: Any = None

    def _counts(self, adata: AnnData) -> AnnData:
        columns = adata.var_names.get_indexer(self.genes)
        if (columns < 0).any():
            raise ValueError("the cells to embed lack genes selected during fit")
        counts = adata.layers[COUNTS_LAYER][:, columns].copy()
        holder = AnnData(X=counts, layers={COUNTS_LAYER: counts})
        holder.obs_names = adata.obs_names.copy()
        holder.var_names = list(self.genes)
        return holder

    def _meta(self, n_cells: int) -> dict[str, Any]:
        s = self.settings
        return {
            "seed": self.seed,
            "n_cells": n_cells,
            "n_latent": s.n_latent,
            "n_hidden": s.n_hidden,
            "n_layers": s.n_layers,
            "max_epochs": s.max_epochs,
            "batch_size": s.batch_size,
            "accelerator": s.accelerator,
            "scvi_tools": metadata.version("scvi-tools"),
            "torch": metadata.version("torch"),
        }

    def _train(self, pool: AnnData) -> Any:
        import scvi

        s = self.settings
        scvi.settings.seed = self.seed
        scvi.model.SCVI.setup_anndata(pool, layer=COUNTS_LAYER)
        model = scvi.model.SCVI(pool, n_latent=s.n_latent, n_hidden=s.n_hidden, n_layers=s.n_layers)
        model.train(
            max_epochs=s.max_epochs,
            accelerator=s.accelerator,
            devices=1,
            train_size=1.0,
            batch_size=s.batch_size,
            early_stopping=False,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        return model

    def _save(self, model: Any, meta: dict[str, Any]) -> None:
        self.cache.directory.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-model-", dir=self.cache.directory))
        try:
            model.save(str(tmp / "m"), overwrite=True, save_anndata=False)
            if not self.cache.model_dir.exists():
                (tmp / "m").rename(self.cache.model_dir)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.cache.write_meta(meta, self.genes)

    def _embed(self, adata: AnnData) -> FloatArray:
        """Latent means of `adata`'s cells: from the cache, else from the scVI model."""
        barcodes = list(adata.obs_names)
        cached = self.cache.lookup(barcodes)
        if cached is not None:
            return cached
        query = self._counts(adata)
        if self._scvi is None:
            import scvi

            self._scvi = scvi.model.SCVI.load(
                str(self.cache.model_dir), adata=query, accelerator=self.settings.accelerator
            )
        latent = np.asarray(self._scvi.get_latent_representation(query), dtype=np.float64)
        self.cache.store(barcodes, latent)
        return latent

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        pool = train if unlabelled is None else unlabelled
        missing = set(train.obs_names) - set(pool.obs_names)
        if missing:
            raise ValueError(f"{len(missing)} labelled cells are not in the unlabelled pool")
        lognorm = log_normalize(pool, self.settings.target_sum)
        self.genes = select_hvgs(lognorm, list(pool.var_names), self.settings.n_top_genes)
        meta = self._meta(pool.n_obs)
        self.cache = LatentCache(
            self.settings.cache_dir, cache_key(meta, list(pool.obs_names), self.genes)
        )
        self._scvi = None
        hit = self.cache.has_model()
        start = time.perf_counter()
        if not hit:
            counts = self._counts(pool)
            self._scvi = self._train(counts)
            self._save(self._scvi, meta)
        pool_latent = self._embed(pool)
        self.fit_info_ = {
            "scvi_cache_hit": hit,
            "scvi_cache_dir": str(self.cache.directory),
            "scvi_s": time.perf_counter() - start,
            "scvi_train_cells": pool.n_obs,
            "n_genes": len(self.genes),
        }
        logger.info("scVI %s: %s", "cache hit" if hit else "trained", self.cache.directory)
        self.mean = pool_latent.mean(axis=0)
        std = pool_latent.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self._scale(self._embed(train))

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return logistic_diagnostics(estimator)

    def _scale(self, latent: FloatArray) -> FloatArray:
        return np.asarray((latent - self.mean) / self.std, dtype=np.float64)

    def _features(self, adata: AnnData) -> FloatArray:
        return self._scale(self._embed(adata))

    def embed(self, adata: AnnData) -> FloatArray:
        """The scVI latent means of `adata`'s cells (unscaled)."""
        return self._embed(adata)

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        return fit_logistic(
            X,
            y,
            l1_ratio=0.0,
            C=float(candidate["C"]),
            max_iter=self.settings.max_iter_lbfgs,
            seed=self.seed,
        )
