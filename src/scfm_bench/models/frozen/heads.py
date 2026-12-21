"""UCE and TranscriptFormer with scGPT's heads: R1 kNN and R2 linear probe.

These run in the benchmark environment and only read the embedding cache, which a separate
step fills in the model's own environment (`models/uce/embed.py`,
`models/transcriptformer/embed.py`). A cell without a cached embedding is an error, never
computed here. Heads, grids and selection are Geneformer's classes, which a test pins to
scGPT's; only where the features come from differs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from anndata import AnnData
from pydantic import Field

from scfm_bench.models.base import FloatArray
from scfm_bench.models.frozen.export import embed_input
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.geneformer.models import GeneformerKnnModel, GeneformerProbeModel
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache
from scfm_bench.models.selection import GridParams
from scfm_bench.models.transcriptformer.settings import TfCheckpoint, TfEmbedSettings, tf_key
from scfm_bench.models.uce.settings import UceCheckpoint, UceEmbedSettings, uce_key


class CachedEmbeddings(ABC):
    """Looks cells up in the cache of the one dataset they belong to."""

    def __init__(self, datasets: list[str]) -> None:
        self.datasets = datasets
        self.dataset: str | None = None
        self.info: dict[str, Any] = {"embed_s": 0.0, "cells_embedded": 0, "cells_from_cache": 0}

    @abstractmethod
    def cache(self, cells: EmbedInput) -> EmbeddingCache:
        """The cache that holds `cells`' embeddings if they were computed."""

    def embed(self, adata: AnnData) -> FloatArray:
        """Cached embeddings of `adata`.

        Models are not told which dataset they run on, so the first call (the training
        cells) finds the one dataset whose cache holds every cell; later calls must use it.

        Raises:
            ValueError: if no cache, or more than one, holds all the cells.
        """
        barcodes = [str(b) for b in adata.obs_names]
        candidates = self.datasets if self.dataset is None else [self.dataset]
        found = []
        for name in candidates:
            cache = self.cache(embed_input(adata, name))
            if not cache.missing(barcodes):
                found.append((name, cache))
        if len(found) != 1:
            raise ValueError(
                f"{len(found)} embedding caches of {candidates} hold these {len(barcodes)} "
                "cells; run the embedding step first (docs/DECISIONS.md, Stage 9c)"
            )
        self.dataset, cache = found[0]
        self.info["cells_from_cache"] += len(barcodes)
        self.info["cache_dir"] = str(cache.directory)
        return np.asarray(cache.lookup(barcodes), dtype=np.float64)


class UceEmbeddings(CachedEmbeddings):
    def __init__(self, ckpt: UceCheckpoint, settings: UceEmbedSettings) -> None:
        super().__init__(["d1-pancreas", "d2-immune", "d3-ms", "d4-pbmc"])
        self.ckpt, self.settings = ckpt, settings

    def cache(self, cells: EmbedInput) -> EmbeddingCache:
        return EmbeddingCache(self.settings.cache_dir, uce_key(self.ckpt, self.settings, cells)[0])


class TfEmbeddings(CachedEmbeddings):
    def __init__(self, ckpt: TfCheckpoint, settings: TfEmbedSettings) -> None:
        super().__init__(sorted(settings.assays))
        self.ckpt, self.settings = ckpt, settings

    def cache(self, cells: EmbedInput) -> EmbeddingCache:
        return EmbeddingCache(self.settings.cache_dir, tf_key(self.ckpt, self.settings, cells)[0])


class UceKnnParams(GridParams):
    checkpoint: UceCheckpoint
    embedding: UceEmbedSettings
    normalize: ClassVar[bool] = False  # raw vectors, as every main run (UCE's are unit length)


class UceProbeParams(UceKnnParams):
    max_iter_lbfgs: int = Field(gt=0)


class TfKnnParams(GridParams):
    checkpoint: TfCheckpoint
    embedding: TfEmbedSettings
    normalize: ClassVar[bool] = False


class TfProbeParams(TfKnnParams):
    max_iter_lbfgs: int = Field(gt=0)


class UceKnnModel(GeneformerKnnModel):
    """R1 on UCE embeddings."""

    params_model = UceKnnParams  # type: ignore[assignment]
    uses_gpu: ClassVar[bool] = False  # reads the cache only
    settings: UceKnnParams  # type: ignore[assignment]

    def _new_embedder(self) -> UceEmbeddings:
        return UceEmbeddings(self.settings.checkpoint, self.settings.embedding)


class UceProbeModel(GeneformerProbeModel):
    """R2 on UCE embeddings."""

    params_model = UceProbeParams  # type: ignore[assignment]
    uses_gpu: ClassVar[bool] = False
    settings: UceProbeParams  # type: ignore[assignment]

    def _new_embedder(self) -> UceEmbeddings:
        return UceEmbeddings(self.settings.checkpoint, self.settings.embedding)


class TfKnnModel(GeneformerKnnModel):
    """R1 on TranscriptFormer embeddings."""

    params_model = TfKnnParams  # type: ignore[assignment]
    uses_gpu: ClassVar[bool] = False
    settings: TfKnnParams  # type: ignore[assignment]

    def _new_embedder(self) -> TfEmbeddings:
        return TfEmbeddings(self.settings.checkpoint, self.settings.embedding)


class TfProbeModel(GeneformerProbeModel):
    """R2 on TranscriptFormer embeddings."""

    params_model = TfProbeParams  # type: ignore[assignment]
    uses_gpu: ClassVar[bool] = False
    settings: TfProbeParams  # type: ignore[assignment]

    def _new_embedder(self) -> TfEmbeddings:
        return TfEmbeddings(self.settings.checkpoint, self.settings.embedding)
