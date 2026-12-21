"""UCE's checkpoint and embedding settings, and the cache key. No torch here."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from scfm_bench.config import Strict
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.scgpt.embed_cache import embedding_key


class UceCheckpoint(Strict):
    """The official code checkout, the weights and UCE's gene tables, with their hashes."""

    repo_dir: Path
    code_sha256: dict[str, str]
    model_dir: Path
    weights: str
    n_layers: Literal[33, 4]
    protein_embeddings: str
    gene_positions: str
    species_offsets: str
    sha256: dict[str, str]


class UceEmbedSettings(Strict):
    """`eval_single_anndata.py`'s settings, plus this benchmark's sampling seed."""

    sample_size: int = Field(gt=0)
    pad_length: int = Field(gt=0)
    sampling_seed: int
    batch_size: int = Field(gt=0)
    versions: dict[str, str]
    cache_dir: Path


def uce_key(
    ckpt: UceCheckpoint, settings: UceEmbedSettings, cells: EmbedInput
) -> tuple[str, dict[str, Any]]:
    """The cache key and its metadata. Batch size is left out: a cell's embedding does not
    depend on it (`embed.py` batches cells of equal length; tested)."""
    meta: dict[str, Any] = {
        "model": "uce",
        "n_layers": ckpt.n_layers,
        "code_sha256": dict(sorted(ckpt.code_sha256.items())),
        "sha256": dict(sorted(ckpt.sha256.items())),
        "sample_size": settings.sample_size,
        "pad_length": settings.pad_length,
        "sampling_seed": settings.sampling_seed,
        "versions": dict(sorted(settings.versions.items())),
        "dataset": cells.dataset,
    }
    return embedding_key(meta, cells.symbols), meta
