"""Fill the embedding cache of one frozen model and dataset. Runs in the model's environment.

Cells already in the cache are skipped, and results are written every `chunk` cells, so an
interrupted step resumes. One writer at a time: the cache's `add` takes a file lock.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.frozen.seal import seal, seal_name
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache

logger = logging.getLogger(__name__)

# One line per step that computed embeddings: head runs only read the cache, so the GPU time
# of these models is recorded here and not in their run.json.
STEPS_FILE = "steps.jsonl"


class Embedder(Protocol):
    """What a model's `embed.py` provides."""

    def key(self, cells: EmbedInput) -> tuple[str, dict[str, Any]]: ...

    def embed(self, cells: EmbedInput) -> npt.NDArray[np.float32]: ...


def fill_cache(
    embedder: Embedder, cells: EmbedInput, cache_dir: Path, chunk: int = 8192
) -> dict[str, Any]:
    """Embed the cells of `cells` that the cache lacks. Returns the step's figures.

    Raises:
        ValueError: if an embedding is not finite.
    """
    key, meta = embedder.key(cells)
    cache = EmbeddingCache(cache_dir, key)
    position = {b: i for i, b in enumerate(cells.barcodes)}
    missing = [position[b] for b in cache.missing(cells.barcodes)]
    start = time.perf_counter()
    for first in range(0, len(missing), chunk):
        part = cells.rows(missing[first : first + chunk])
        vectors = embedder.embed(part)
        if not np.isfinite(vectors).all():
            raise ValueError("an embedding has a non-finite value")
        cache.add(part.barcodes, vectors, meta)
        done = first + len(part.barcodes)
        rate = done / (time.perf_counter() - start)
        logger.info("%d of %d cells, %.1f cells/s", done, len(missing), rate)
    step = {
        "dataset": cells.dataset,
        "cache_dir": str(cache.directory),
        "cells": len(cells.barcodes),
        "cells_embedded": len(missing),
        "seconds": time.perf_counter() - start,
    }
    if missing:
        with (cache.directory / STEPS_FILE).open("a") as handle:
            handle.write(json.dumps(step) + "\n")
    return step


def fill_and_seal(
    embedder: Embedder, cells: EmbedInput, cache_dir: Path, family: str
) -> dict[str, Any]:
    """`fill_cache`, then seal the complete cache (Stage 9d): head runs wait for the seal."""
    step = fill_cache(embedder, cells, cache_dir)
    name = seal_name(family, cells.dataset)
    return {**step, "seal": seal(name, Path(step["cache_dir"]), cells.barcodes)}
