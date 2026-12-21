"""The smoke of a frozen model, before any benchmark run. Runs in the model's environment.

  python -m scfm_bench.models.frozen.smoke --family uce --input <npz> --out <json> \
      --batch-sizes 1 8 16 [--n-cells 256]

The input must hold training and validation cells only (`frozen.export --sides train val`).
For each batch size it embeds the cells with the most expressed genes plus random ones, and
records peak GPU memory and cells per second (tokenisation included), or that memory ran
out. For UCE, whose sequence length varies a little between cells, it also runs one batch at
the longest input the model accepts (`pad_length`), which bounds the memory of any cell.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scfm_bench.models.frozen.inputs import EmbedInput

logger = logging.getLogger(__name__)
CONFIGS = {
    "uce": Path("configs/models/uce_knn.yaml"),
    "transcriptformer": Path("configs/models/transcriptformer_knn.yaml"),
}


def _embedder(family: str, model: Path, batch_size: int) -> Any:
    if family == "uce":
        from scfm_bench.models.uce.embed import from_config
    else:
        from scfm_bench.models.transcriptformer.embed import from_config  # type: ignore[assignment]
    return from_config(model, batch_size)


def smoke_rows(cells: EmbedInput, n: int, seed: int) -> list[int]:
    """Half the cells with the most expressed genes, half drawn at random from the rest."""
    expressed = np.diff(cells.counts.indptr)
    order = np.argsort(-expressed, kind="stable")
    top = order[: n // 2]
    rest = np.random.default_rng(seed).choice(order[n // 2 :], n - len(top), replace=False)
    return [int(i) for i in np.concatenate([top, rest])]


def _timed(call: Any, n: int) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        call()
        status = "ok"
    except torch.cuda.OutOfMemoryError:
        status = "out_of_memory"
    seconds = time.perf_counter() - start
    return {
        "status": status,
        "seconds": seconds,
        "cells_per_second": n / seconds if status == "ok" else None,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Memory and speed of a frozen model.")
    parser.add_argument("--family", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--n-cells", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cells = EmbedInput.load(args.input)
    picked = cells.rows(smoke_rows(cells, args.n_cells, args.seed))
    model = args.model or CONFIGS[args.family]
    embedder = _embedder(args.family, model, args.batch_sizes[0])
    results = []
    for size in args.batch_sizes:
        embedder.settings = embedder.settings.model_copy(update={"batch_size": size})
        if args.family == "transcriptformer":
            # Its compiled attention is tied to one batch size: start again for each.
            embedder.cfg.model.inference_config.batch_size = size
            embedder._model = None
            torch.compiler.reset()
        embedder.model()
        embedder.embed(picked.rows(range(min(2 * size, args.n_cells))))  # compile, warm up
        row = {"batch_size": size, **_timed(lambda: embedder.embed(picked), args.n_cells)}
        if args.family == "uce":
            length = embedder.settings.pad_length
            tokens = np.zeros((size, length), dtype=np.int32)
            row["at_pad_length"] = _timed(lambda t=tokens, n=length: embedder.forward(t, n), size)
        results.append(row)
        logger.info("%s", row)
    report = {
        "family": args.family,
        "dataset": cells.dataset,
        "input_cells": len(cells.barcodes),
        "n_cells": args.n_cells,
        "max_expressed_genes": int(np.diff(picked.counts.indptr).max()),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
