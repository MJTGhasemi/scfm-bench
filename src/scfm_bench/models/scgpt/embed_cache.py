"""On-disk cache of frozen scGPT cell embeddings, shared by R1 and R2 runs.

A frozen model embeds each cell from that cell's counts alone (tokens are seeded per
cell, see `tokens.py`), so an embedding can be reused by every run with the same
checkpoint, genes, settings and seed. The run that computes an embedding pays its GPU
time; later runs record a cache hit. Entries are keyed by barcode inside a key directory;
the key covers everything that changes an embedding, including the dataset's gene list,
so barcodes of different datasets never meet in one directory.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# Embeddings and barcodes in one file, so one rename replaces both.
CACHE_FILE = "embeddings.npz"
META_FILE = "meta.json"
LOCK_FILE = ".lock"
# Set to 1 for head runs that may only read (Stage 9d): `add` then refuses to write, so a
# missing embedding stops the run instead of being computed next to other readers.
READONLY_ENV = "SCFM_EMBED_CACHE_READONLY"


def embedding_key(meta: Mapping[str, Any], genes: Sequence[str]) -> str:
    """SHA-256 of the settings in `meta` and the gene list."""
    payload = json.dumps({"meta": dict(meta), "genes": list(genes)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class EmbeddingCache:
    """Embeddings of one key: a matrix and the barcodes of its rows."""

    def __init__(self, root: Path, key: str) -> None:
        self.directory = root / key

    def _read(self) -> tuple[list[str], npt.NDArray[np.float32]]:
        path = self.directory / CACHE_FILE
        if not path.is_file():
            return [], np.zeros((0, 0), dtype=np.float32)
        with np.load(path, allow_pickle=False) as stored:
            barcodes = [str(b) for b in stored["barcodes"]]
            matrix = np.asarray(stored["embeddings"], dtype=np.float32)
        if len(barcodes) != matrix.shape[0]:
            raise ValueError(f"{path}: barcodes and embeddings differ in length")
        return barcodes, matrix

    def missing(self, barcodes: Sequence[str]) -> list[str]:
        """Barcodes of `barcodes` that have no stored embedding, in input order."""
        known = set(self._read()[0])
        return [b for b in barcodes if b not in known]

    def lookup(self, barcodes: Sequence[str]) -> npt.NDArray[np.float32]:
        """Stored embeddings of `barcodes`, in order.

        Raises:
            KeyError: if any barcode has none.
        """
        stored, matrix = self._read()
        index = {b: i for i, b in enumerate(stored)}
        absent = [b for b in barcodes if b not in index]
        if absent:
            raise KeyError(f"{len(absent)} barcodes have no cached embedding, e.g. {absent[:3]}")
        return np.asarray(matrix[[index[b] for b in barcodes]], dtype=np.float32)

    def add(
        self, barcodes: Sequence[str], embeddings: npt.NDArray[np.float32], meta: Mapping[str, Any]
    ) -> None:
        """Append new rows and rewrite the files atomically (temp file, then rename).

        Raises:
            ValueError: if a barcode is already stored or shapes disagree.
            RuntimeError: if the process is marked read-only (`READONLY_ENV`).
        """
        if os.environ.get(READONLY_ENV) == "1":
            raise RuntimeError(
                f"{READONLY_ENV}=1: this process may not write the embedding cache "
                f"({len(barcodes)} cells are missing from {self.directory}); "
                "run the embedding step first"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._locked():
            self._add(barcodes, embeddings, meta)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """One writer at a time: reading, merging and replacing the file is one step."""
        with (self.directory / LOCK_FILE).open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _add(
        self, barcodes: Sequence[str], embeddings: npt.NDArray[np.float32], meta: Mapping[str, Any]
    ) -> None:
        stored, matrix = self._read()
        overlap = set(stored) & set(barcodes)
        if overlap:
            raise ValueError(f"{len(overlap)} barcodes are already cached")
        if embeddings.shape[0] != len(barcodes):
            raise ValueError("one embedding row per barcode expected")
        merged = embeddings if not stored else np.vstack([matrix, embeddings])
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=".npz")
        os.close(fd)
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                embeddings=merged.astype(np.float32),
                barcodes=np.asarray([*stored, *barcodes], dtype=str),
            )
        Path(tmp).replace(self.directory / CACHE_FILE)
        (self.directory / META_FILE).write_text(json.dumps(dict(meta), indent=2, sort_keys=True))
