"""The smallest Geneformer runs that can fail, before any benchmark run (Stage 6).

Usage (Geneformer environment):
  python -m scfm_bench.models.geneformer.smoke subset --dataset <dataset.yaml> --out <dir>
  python -m scfm_bench.models.geneformer.smoke throughput --dataset <dataset.yaml> --out <dir>

subset      Embed `--n-train` training cells and every validation cell of the IID split
            (stratified sample), check the shape and that the values are finite, then fit
            R1's kNN head on the training cells and score validation cells. Passes when
            validation macro-F1 is far above the majority class's (at least `--min-ratio`
            times). Test cells are never read.
throughput  Embed `--n-cells` random training cells of the IID split at each batch size in
            `--batch-sizes`, longest cells first. Reports peak GPU memory, cells per second
            and mean tokens per cell: the inputs of the batch-size choice and the forecast.
            Also reports the token length of every cell of the dataset (no labels needed).
Writes one JSON file per call under `--out`. Embeddings here go to a scratch cache under
`--out`, never to the benchmark cache.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scfm_bench.config import compose_run_config, read_yaml_mapping
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.geneformer.models import (
    GeneformerCheckpoint,
    GeneformerEmbedder,
    GeneformerEmbedSettings,
    knn_head,
)
from scfm_bench.models.selection import macro_f1_on
from scfm_bench.runner import load_dataset

logger = logging.getLogger(__name__)


def _stratified(labels: Sequence[str], n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.asarray(labels)
    picked = []
    for cls in sorted(set(labels)):
        idx = np.flatnonzero(arr == cls)
        take = max(1, round(n * len(idx) / len(arr)))
        picked.append(rng.choice(idx, min(take, len(idx)), replace=False))
    return np.sort(np.concatenate(picked))


def _embedder(model: Path, out: Path, batch_size: int | None = None) -> GeneformerEmbedder:
    params = read_yaml_mapping(model)["params"]
    emb = {**params["embedding"], "cache_dir": out / "cache"}
    if batch_size is not None:
        emb["batch_size"] = batch_size
        emb["cache_dir"] = out / f"cache_bs{batch_size}"
    return GeneformerEmbedder(
        GeneformerCheckpoint.model_validate(params["checkpoint"]),
        GeneformerEmbedSettings.model_validate(emb),
    )


def subset(args: argparse.Namespace) -> dict[str, Any]:
    config = compose_run_config(args.dataset, args.model, split="iid", regime="zero_shot_knn")
    loaded = load_dataset(config, args.seed)
    train = loaded.adata[list(loaded.split.train)]
    val = loaded.adata[list(loaded.split.val)]
    y_train_all = train.obs[LABEL_COL].astype(str).tolist()
    train = train[_stratified(y_train_all, args.n_train, args.seed)].copy()
    embedder = _embedder(args.model, args.out)
    start = time.perf_counter()
    X_train = embedder.embed(train)
    X_val = embedder.embed(val)
    seconds = time.perf_counter() - start
    y_train = train.obs[LABEL_COL].astype(str).tolist()
    y_val = val.obs[LABEL_COL].astype(str).tolist()
    knn = knn_head(X_train, y_train, 10, None)
    predicted = [str(p) for p in knn.predict(X_val)]
    majority = Counter(y_train).most_common(1)[0][0]
    f1 = macro_f1_on(y_val, predicted)
    f1_majority = macro_f1_on(y_val, [majority] * len(y_val))
    return {
        "dataset": config.dataset.name,
        "split": "iid",
        "n_train": len(y_train),
        "n_val": len(y_val),
        "embedding_shape_train": list(X_train.shape),
        "embedding_shape_val": list(X_val.shape),
        "all_finite": bool(np.isfinite(X_train).all() and np.isfinite(X_val).all()),
        "embed_seconds": seconds,
        "val_macro_f1_knn": f1,
        "val_macro_f1_majority": f1_majority,
        "val_accuracy_knn": float(np.mean(np.asarray(predicted) == np.asarray(y_val))),
        "passed": bool(
            np.isfinite(X_train).all() and f1 >= args.min_ratio * f1_majority and f1 > 0.5
        ),
        "embedding": embedder.info,
    }


def throughput(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    config = compose_run_config(args.dataset, args.model, split="iid", regime="zero_shot_knn")
    loaded = load_dataset(config, args.seed)
    adata = loaded.adata
    # Token lengths of every cell: tokenisation reads counts only, no labels.
    probe = _embedder(args.model, args.out)
    all_lengths = np.asarray([len(t) for t in probe.tokens(adata, probe._columns(adata))])
    train = adata[list(loaded.split.train)]
    rows = np.sort(
        np.random.default_rng(args.seed).choice(train.n_obs, args.n_cells, replace=False)
    )
    cells = train[rows].copy()
    results = []
    for batch_size in args.batch_sizes:
        embedder = _embedder(args.model, args.out, batch_size)
        embedder._encoder_on_gpu()  # load before timing
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            embedder.embed(cells)
            torch.cuda.synchronize()
            status = "ok"
        except torch.OutOfMemoryError:
            status = "out_of_memory"
        seconds = time.perf_counter() - start
        results.append(
            {
                "batch_size": batch_size,
                "status": status,
                "seconds": seconds,
                "cells_per_second": args.n_cells / seconds if status == "ok" else None,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                "mean_tokens": embedder.info.get("mean_tokens_embedded"),
            }
        )
        del embedder
        torch.cuda.empty_cache()
        logger.info("%s", results[-1])
    return {
        "dataset": config.dataset.name,
        "n_cells_dataset": int(adata.n_obs),
        "tokens_all_cells": {
            "mean": float(all_lengths.mean()),
            "p50": float(np.median(all_lengths)),
            "p95": float(np.percentile(all_lengths, 95)),
            "max": int(all_lengths.max()),
            "share_truncated": float(
                np.mean(
                    all_lengths >= read_yaml_mapping(args.model)["params"]["embedding"]["max_len"]
                )
            ),
        },
        "sample_n_cells": args.n_cells,
        "sample_mean_tokens": float(all_lengths[np.isin(adata.obs_names, cells.obs_names)].mean()),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["subset", "throughput"])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("configs/models/geneformer_knn.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--min-ratio", type=float, default=3.0)
    parser.add_argument("--n-cells", type=int, default=512)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64, 100])
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result = subset(args) if args.stage == "subset" else throughput(args)
    name = f"{args.stage}_{result['dataset']}.json"
    (args.out / name).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "embedding"}, indent=2))


if __name__ == "__main__":
    main()
