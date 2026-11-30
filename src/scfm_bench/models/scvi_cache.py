"""On-disk cache of a trained scVI model and the latent vectors it produced.

One directory per key (the key identifies the training cells, genes, settings and seed):
  meta.json          what the key was computed from
  genes.json         the genes the model was trained on, in order
  model/             the scvi-tools save directory
  latent/<id>.npz    barcodes and latent vectors of one batch of embedded cells
Files are written to a temporary name and renamed, so a reader never sees a partial file.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scfm_bench.models.base import FloatArray

META_FILE = "meta.json"
GENES_FILE = "genes.json"
MODEL_DIR = "model"
LATENT_DIR = "latent"


def cache_key(meta: dict[str, Any], barcodes: Sequence[str], genes: Sequence[str]) -> str:
    """Hash of the settings, the training barcodes (order-free) and the genes (ordered)."""
    digest = hashlib.sha256()
    digest.update(json.dumps(meta, sort_keys=True).encode())
    digest.update("\n".join(sorted(barcodes)).encode())
    digest.update(b"\x00")
    digest.update("\n".join(genes).encode())
    return digest.hexdigest()[:20]


def _write_atomic(path: Path, write: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class LatentCache:
    """The cache directory of one key."""

    def __init__(self, root: Path, key: str) -> None:
        self.directory = root / key

    @property
    def model_dir(self) -> Path:
        return self.directory / MODEL_DIR

    def has_model(self) -> bool:
        return (self.directory / META_FILE).is_file() and self.model_dir.is_dir()

    def write_meta(self, meta: dict[str, Any], genes: Sequence[str]) -> None:
        """Mark the model as complete. Called after the model directory is in place."""
        _write_atomic(self.directory / GENES_FILE, lambda p: p.write_text(json.dumps(list(genes))))
        _write_atomic(
            self.directory / META_FILE, lambda p: p.write_text(json.dumps(meta, indent=2))
        )

    def store(self, barcodes: Sequence[str], latent: FloatArray) -> None:
        """Save the latent vectors of `barcodes`."""
        if len(barcodes) != latent.shape[0]:
            raise ValueError(f"{len(barcodes)} barcodes for {latent.shape[0]} latent rows")
        name = hashlib.sha256("\n".join(barcodes).encode()).hexdigest()[:20]

        def write(tmp: Path) -> None:
            with tmp.open("wb") as handle:
                np.savez(handle, barcodes=np.asarray(barcodes, dtype=str), latent=latent)

        _write_atomic(self.directory / LATENT_DIR / f"{name}.npz", write)

    def lookup(self, barcodes: Sequence[str]) -> FloatArray | None:
        """Latent vectors of `barcodes` in order, or None if any of them is not cached."""
        known: dict[str, FloatArray] = {}
        for path in sorted((self.directory / LATENT_DIR).glob("*.npz")):
            with np.load(path) as stored:
                known.update(zip(stored["barcodes"].tolist(), stored["latent"], strict=True))
        if any(b not in known for b in barcodes):
            return None
        return np.stack([known[b] for b in barcodes]).astype(np.float64)
