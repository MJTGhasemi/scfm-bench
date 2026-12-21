"""TranscriptFormer's checkpoint and embedding settings, and the cache key. No torch here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import Field

from scfm_bench.config import Strict
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.scgpt.embed_cache import embedding_key

UNKNOWN_ASSAY = "unknown"


class TfCheckpoint(Strict):
    """The unpacked weights archive (config, weights, vocabularies) and its file hashes."""

    checkpoint_dir: Path
    sha256: dict[str, str]


class TfEmbedSettings(Strict):
    """The package's inference defaults, and the assay label of every batch."""

    clip_counts: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    precision: str = Field(pattern="^16-mixed$")
    # dataset -> batch -> a label of the checkpoint's assay vocabulary.
    assays: dict[str, dict[str, str]]
    versions: dict[str, str]
    cache_dir: Path


def assay_labels(settings: TfEmbedSettings, cells: EmbedInput) -> list[str]:
    """Each cell's assay label.

    Raises:
        ValueError: if the config has no label for the dataset or for one of its batches.
    """
    mapping = settings.assays.get(cells.dataset)
    if mapping is None:
        raise ValueError(f"no assay mapping for dataset {cells.dataset!r}")
    absent = sorted(set(cells.batches) - set(mapping))
    if absent:
        raise ValueError(f"no assay label for batches {absent} of {cells.dataset!r}")
    return [mapping[b] for b in cells.batches]


def tf_key(
    ckpt: TfCheckpoint, settings: TfEmbedSettings, cells: EmbedInput
) -> tuple[str, dict[str, Any]]:
    """The cache key and its metadata, with a hash of the dataset's assay mapping."""
    assays = json.dumps(settings.assays[cells.dataset], sort_keys=True)
    meta: dict[str, Any] = {
        "model": "transcriptformer",
        "sha256": dict(sorted(ckpt.sha256.items())),
        "clip_counts": settings.clip_counts,
        "precision": settings.precision,
        "batch_size": settings.batch_size,
        "versions": dict(sorted(settings.versions.items())),
        "dataset": cells.dataset,
        "assays_sha256": hashlib.sha256(assays.encode()).hexdigest(),
    }
    return embedding_key(meta, cells.ensembl_ids), meta
