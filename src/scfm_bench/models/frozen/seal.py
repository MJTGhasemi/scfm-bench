"""Seal a finished embedding cache and check a sealed one (Stage 9d).

An embedding step runs alone and ends by sealing its cache: every expected cell is present,
every value is finite, and the SHA-256 of the cache file goes into a small record under
`results/cache/sealed/`. Head runs may read a cache in parallel only after `verify` has
found the file unchanged against that record. Head runs themselves never write a cache:
they run with `SCFM_EMBED_CACHE_READONLY=1` (see `embed_cache.py`).

  python -m scfm_bench.models.frozen.seal verify uce__d1-pancreas scgpt__d4-pbmc__seed0 ...

Uses numpy only, so it runs in every model environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from scfm_bench.models.scgpt.embed_cache import CACHE_FILE

SEAL_DIR = Path("results/cache/sealed")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def seal_name(family: str, dataset: str, seed: int | None = None) -> str:
    """Name of a cache's seal: family, dataset and, where embeddings depend on it, the seed."""
    return f"{family}__{dataset}" + ("" if seed is None else f"__seed{seed}")


def seal(
    name: str, directory: Path, barcodes: Sequence[str], seal_dir: Path = SEAL_DIR
) -> dict[str, Any]:
    """Check that the cache in `directory` is complete for `barcodes`, then record its hash.

    Raises:
        ValueError: if a cell is missing, a value is not finite, or an existing seal of
            that name holds another hash (a sealed cache must not change).
    """
    path = directory / CACHE_FILE
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    with np.load(path, allow_pickle=False) as stored:
        known = {str(b) for b in stored["barcodes"]}
        matrix = stored["embeddings"]
    absent = [b for b in barcodes if b not in known]
    if absent:
        raise ValueError(f"{name}: {len(absent)} of {len(barcodes)} cells have no embedding")
    if matrix.shape[0] != len(known):
        raise ValueError(f"{name}: {matrix.shape[0]} rows for {len(known)} distinct barcodes")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name}: an embedding has a non-finite value")
    record = {
        "name": name,
        "cache_dir": str(directory),
        "cells_expected": len(barcodes),
        "cells_stored": int(matrix.shape[0]),
        "dim": int(matrix.shape[1]),
        "embeddings_sha256": _sha256(path),
    }
    target = seal_dir / f"{name}.json"
    if target.is_file():
        before = json.loads(target.read_text())
        if before["embeddings_sha256"] != record["embeddings_sha256"]:
            raise ValueError(f"{name} is sealed with another hash; a sealed cache must not change")
        return dict(before)
    record["sealed_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    seal_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def verify(name: str, seal_dir: Path = SEAL_DIR) -> dict[str, Any]:
    """The seal of `name`, after checking the cache file against it.

    Raises:
        ValueError: if there is no seal of that name or the file's hash differs.
    """
    target = seal_dir / f"{name}.json"
    if not target.is_file():
        raise ValueError(f"no seal {target}: the embedding step of {name} has not finished")
    record: dict[str, Any] = json.loads(target.read_text())
    found = _sha256(Path(record["cache_dir"]) / CACHE_FILE)
    if found != record["embeddings_sha256"]:
        raise ValueError(f"{name}: the cache has SHA-256 {found}, sealed as {record}")
    return record


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check sealed embedding caches.")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("names", nargs="+")
    args = parser.parse_args(argv)
    for name in args.names:
        record = verify(name)
        print(f"ok {name}: {record['cells_stored']} cells, {record['embeddings_sha256']}")


if __name__ == "__main__":
    main()
