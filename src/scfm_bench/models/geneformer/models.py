"""F2 Geneformer, frozen embeddings: R1 kNN and R2 linear probe (Stage 6, reduced form).

Embeddings are Geneformer V2's `<cls>` embeddings from the second-to-last layer, computed
from the official rank-value encoding (`tokens.py`, `backbone.py`). A frozen model embeds
each cell from that cell's counts alone and the encoding has no randomness, so an
embedding depends on the cell, not on the seed: one cache per dataset serves every seed,
split and regime. The heads, grids and selection rule are those of scGPT's R1 and R2
(`configs/models/geneformer_*.yaml`; docs/DECISIONS.md, Stage 6).

torch and transformers are imported inside methods, so this module (and the model
registry) imports in the baseline environment; running these models needs
`envs/geneformer`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np
from anndata import AnnData
from pydantic import Field

from scfm_bench.config import Strict
from scfm_bench.models.base import FloatArray
from scfm_bench.models.geneformer import genes as gm
from scfm_bench.models.geneformer.tokens import RankSettings, rank_value_tokens
from scfm_bench.models.lr import fit_logistic, logistic_diagnostics
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache, embedding_key
from scfm_bench.models.selection import Estimator, GridParams, GridSearchModel, check_class_weight

logger = logging.getLogger(__name__)

DICTIONARY_KEYS = ("token", "median", "mapping")


class GeneformerCheckpoint(Strict):
    """The pretrained checkpoint and the gene dictionaries, with their hashes."""

    checkpoint_dir: Path
    checkpoint_sha256: dict[str, str]
    dictionaries: dict[str, Path]
    dictionaries_sha256: dict[str, str]


class GeneformerEmbedSettings(Strict):
    """`EmbExtractor` settings: input size, layer offset, forward batch size."""

    max_len: int = Field(gt=2)
    emb_layer: int = Field(le=0)
    batch_size: int = Field(gt=0)
    cache_dir: Path


def _versions() -> dict[str, str]:
    return {n: metadata.version(n) for n in ("geneformer", "torch", "transformers")}


class GeneformerEmbedder:
    """Frozen Geneformer embeddings of cells, computed once per dataset and cached on disk."""

    def __init__(self, ckpt: GeneformerCheckpoint, settings: GeneformerEmbedSettings) -> None:
        if set(ckpt.dictionaries) != set(DICTIONARY_KEYS) or set(ckpt.dictionaries_sha256) != set(
            DICTIONARY_KEYS
        ):
            raise ValueError(f"dictionaries and their hashes must name exactly {DICTIONARY_KEYS}")
        self.ckpt = ckpt
        self.settings = settings
        self.dicts = gm.GeneDictionaries.load(ckpt.dictionaries, ckpt.dictionaries_sha256)
        self.columns: gm.TokenColumns | None = None
        self._encoder: Any = None
        self.info: dict[str, Any] = {"embed_s": 0.0, "cells_embedded": 0, "cells_from_cache": 0}

    def _columns(self, adata: AnnData) -> gm.TokenColumns:
        """The token columns, fixed by the first call (the training cells)."""
        columns = gm.token_columns(gm.gene_targets(adata, self.dicts), self.dicts)
        if self.columns is None:
            self.columns = columns
        elif columns != self.columns:
            raise ValueError(
                "cells passed later have a different gene list from the training cells"
            )
        return columns

    def _meta(self) -> dict[str, Any]:
        s = self.settings
        return {
            "model": "geneformer",
            "checkpoint_sha256": dict(sorted(self.ckpt.checkpoint_sha256.items())),
            "dictionaries_sha256": dict(sorted(self.ckpt.dictionaries_sha256.items())),
            "max_len": s.max_len,
            "emb_layer": s.emb_layer,
            "batch_size": s.batch_size,
            **_versions(),
        }

    def _encoder_on_gpu(self) -> Any:
        if self._encoder is None:
            from scfm_bench.models.geneformer.backbone import cuda_device, load_encoder

            self._encoder = load_encoder(
                self.ckpt.checkpoint_dir, self.ckpt.checkpoint_sha256, cuda_device()
            )
        return self._encoder

    def tokens(self, adata: AnnData, columns: gm.TokenColumns) -> list[np.ndarray]:
        """Rank-value tokens of every cell of `adata`."""
        counts = gm.column_counts(adata, columns)
        settings = RankSettings(
            cls_id=self.dicts.special("<cls>"),
            eos_id=self.dicts.special("<eos>"),
            max_len=self.settings.max_len,
        )
        return rank_value_tokens(
            counts,
            gm.total_counts(adata),
            np.asarray([self.dicts.token_ids[g] for g in columns.genes], dtype=np.int64),
            np.asarray([self.dicts.medians[g] for g in columns.genes], dtype=np.float64),
            settings,
        )

    def embed(self, adata: AnnData) -> FloatArray:
        columns = self._columns(adata)
        key_genes = [
            f"{g}<-{','.join(map(str, s))}"
            for g, s in zip(columns.genes, columns.sources, strict=True)
        ]
        cache = EmbeddingCache(self.settings.cache_dir, embedding_key(self._meta(), key_genes))
        barcodes = [str(b) for b in adata.obs_names]
        missing = cache.missing(barcodes)
        if missing:
            from scfm_bench.models.geneformer.backbone import cuda_device, embed_cls

            start = time.perf_counter()
            subset = adata[adata.obs_names.get_indexer(missing)]
            tokens = self.tokens(subset, columns)
            vectors = embed_cls(
                self._encoder_on_gpu(),
                tokens,
                pad_id=self.dicts.special("<pad>"),
                cls_id=self.dicts.special("<cls>"),
                emb_layer=self.settings.emb_layer,
                batch_size=self.settings.batch_size,
                device=cuda_device(),
            )
            cache.add(missing, vectors, self._meta())
            self.info["embed_s"] += time.perf_counter() - start
            self.info["cells_embedded"] += len(missing)
            self.info["mean_tokens_embedded"] = float(np.mean([len(t) for t in tokens]))
        self.info["cells_from_cache"] += len(barcodes) - len(missing)
        self.info["cache_dir"] = str(cache.directory)
        self.info["n_token_columns"] = len(columns.genes)
        return np.asarray(cache.lookup(barcodes), dtype=np.float64)


class CellEmbedder(Protocol):
    """What the heads need of an embedder: features of cells, and facts for run.json."""

    info: dict[str, Any]

    def embed(self, adata: AnnData) -> FloatArray: ...


def knn_head(
    X: FloatArray, y: Sequence[str], n_neighbors: int, few_shot_k: int | None
) -> Estimator:
    """scGPT R1's head: uniform-vote kNN, Euclidean; neighbours capped at k in few-shot runs."""
    from sklearn.neighbors import KNeighborsClassifier

    neighbours = min(int(n_neighbors), X.shape[0])
    if few_shot_k is not None:
        neighbours = min(neighbours, few_shot_k)
    model = KNeighborsClassifier(n_neighbors=neighbours, weights="uniform")
    model.fit(X, list(y))
    return model


def probe_head(
    X: FloatArray, y: Sequence[str], candidate: dict[str, Any], max_iter: int, seed: int
) -> Estimator:
    """scGPT R2's head: L2 logistic regression (B1's L2 grid point `candidate`)."""
    return fit_logistic(
        X,
        y,
        l1_ratio=0.0,
        C=float(candidate["C"]),
        max_iter=max_iter,
        seed=seed,
        class_weight=check_class_weight(candidate["class_weight"]),
    )


class GeneformerKnnParams(GridParams):
    checkpoint: GeneformerCheckpoint
    embedding: GeneformerEmbedSettings
    # Stage 7 sensitivity only (docs/DECISIONS.md): unit-length embeddings before the kNN
    # head. The official recipe, and every main run, uses the raw vectors (False).
    normalize: bool = False


def unit_length(features: FloatArray) -> FloatArray:
    """Rows scaled to unit Euclidean length (a zero row stays zero)."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return np.asarray(features / np.where(norms > 0, norms, 1.0), dtype=np.float64)


class GeneformerKnnModel(GridSearchModel):
    """R1: kNN on frozen Geneformer embeddings, as scGPT R1 (10 neighbours, no tuning)."""

    params_model = GeneformerKnnParams
    grid_keys = frozenset({"n_neighbors"})
    regimes: ClassVar[frozenset[str]] = frozenset({"zero_shot_knn"})
    uses_gpu: ClassVar[bool] = True
    settings: GeneformerKnnParams

    def _new_embedder(self) -> CellEmbedder:
        """Where the features come from; the Stage 9 models override this and nothing else."""
        return GeneformerEmbedder(self.settings.checkpoint, self.settings.embedding)

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.embedder = self._new_embedder()
        features = self.embedder.embed(train)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return unit_length(features) if self.settings.normalize else features

    def _features(self, adata: AnnData) -> FloatArray:
        features = self.embedder.embed(adata)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return unit_length(features) if self.settings.normalize else features

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        return knn_head(X, y, int(candidate["n_neighbors"]), self.few_shot_k)

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return {"n_neighbors_used": int(estimator.n_neighbors)}


class GeneformerProbeParams(GridParams):
    checkpoint: GeneformerCheckpoint
    embedding: GeneformerEmbedSettings
    max_iter_lbfgs: int = Field(gt=0)


class GeneformerProbeModel(GridSearchModel):
    """R2: L2 logistic regression on standardised frozen embeddings, as scGPT R2."""

    params_model = GeneformerProbeParams
    grid_keys = frozenset({"C", "class_weight"})
    regimes: ClassVar[frozenset[str]] = frozenset({"linear_probe"})
    uses_gpu: ClassVar[bool] = True
    settings: GeneformerProbeParams

    def _new_embedder(self) -> CellEmbedder:
        """Where the features come from; the Stage 9 models override this and nothing else."""
        return GeneformerEmbedder(self.settings.checkpoint, self.settings.embedding)

    def _fit_features(self, train: AnnData, unlabelled: AnnData | None) -> FloatArray:
        self.embedder = self._new_embedder()
        features = self.embedder.embed(train)
        self.mean = features.mean(axis=0)
        std = features.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return self._scale(features)

    def _scale(self, features: FloatArray) -> FloatArray:
        return np.asarray((features - self.mean) / self.std, dtype=np.float64)

    def _features(self, adata: AnnData) -> FloatArray:
        features = self._scale(self.embedder.embed(adata))
        self.fit_info_ = {**self.fit_info_, "embedding": self.embedder.info}
        return features

    def _fit_estimator(
        self, X: FloatArray, y: Sequence[str], candidate: dict[str, Any]
    ) -> Estimator:
        return probe_head(X, y, candidate, self.settings.max_iter_lbfgs, self.seed)

    def _fit_diagnostics(self, estimator: Estimator) -> dict[str, Any]:
        return logistic_diagnostics(estimator)
