"""The smallest scGPT runs that can fail, before any benchmark run (Stage 5).

Usage (scGPT environment):
  python -m scfm_bench.models.scgpt.smoke --stage overfit --dataset <dataset.yaml> \
      --finetune configs/models/scgpt_finetune.yaml --embed configs/models/scgpt_knn.yaml

Stages, run in this order:
  overfit  fine-tune on 32 training cells for `--steps` steps; passes when every one of
           them is predicted correctly. Catches a broken loss, labels or optimiser.
  subset   fine-tune one epoch on `--n-train` training cells, score validation cells, and
           embed `--n-embed` cells with the frozen model. Reports seconds per step, cells
           per second and peak GPU memory, the inputs of the cost forecast.
Only training and validation cells of the chosen split are read; test cells never are.
Writes one JSON file per stage under `--out`.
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

from scfm_bench.config import compose_run_config, read_yaml_mapping
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.scgpt.models import (
    CheckpointParams,
    EmbedSettings,
    FineTuneParams,
    _Embedder,
    _Genes,
    select_hvgs_raw,
)
from scfm_bench.models.scgpt.tokens import TokenSettings, tokenize_cells
from scfm_bench.models.selection import macro_f1_on
from scfm_bench.runner import load_dataset

logger = logging.getLogger(__name__)


def _stratified(labels: Sequence[str], n: int, seed: int) -> np.ndarray:
    """Indices of about `n` cells, the same share of each class as in `labels`."""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels)
    picked = []
    for cls in sorted(set(labels)):
        idx = np.flatnonzero(labels_arr == cls)
        take = max(1, round(n * len(idx) / len(labels_arr)))
        picked.append(rng.choice(idx, min(take, len(idx)), replace=False))
    return np.sort(np.concatenate(picked))


def run_stage(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from scfm_bench.models.scgpt.backbone import (
        FineTuneSettings,
        build_model,
        cuda_device,
        fine_tune,
        predict_logits,
    )

    config = compose_run_config(args.dataset, args.finetune, split=args.split, regime="fine_tune")
    loaded = load_dataset(config, args.seed)
    adata, split = loaded.adata, loaded.split
    train = adata[list(split.train)]
    val = adata[list(split.val)]
    params = FineTuneParams.model_validate(read_yaml_mapping(args.finetune)["params"])
    genes = _Genes(params.checkpoint)
    device = cuda_device()
    torch.cuda.reset_peak_memory_stats()

    n_train = 32 if args.stage == "overfit" else args.n_train
    idx = _stratified(train.obs[LABEL_COL].astype(str).tolist(), n_train, args.seed)
    sub = train[idx].copy()
    collapsed = genes.collapse(sub)
    if params.n_hvg is None:
        raise ValueError("the smoke stages select genes; set n_hvg in the fine-tuning config")
    # 32 cells are a few-shot-sized set; the subset stage uses the full-data flavour.
    flavor = params.hvg_flavor_few_shot if args.stage == "overfit" else params.hvg_flavor
    hvgs = select_hvgs_raw(collapsed.counts, collapsed.tokens, params.n_hvg, flavor)
    position = {g: j for j, g in enumerate(collapsed.tokens)}
    classes = sorted(sub.obs[LABEL_COL].astype(str).unique())
    index = {c: i for i, c in enumerate(classes)}
    settings = TokenSettings(genes.ckpt.cls_id, 0.0, params.n_bins, params.max_len, False)

    def tokens_of(cells: Any) -> list[Any]:
        counts = genes.collapse(cells).counts[:, [position[g] for g in hvgs]]
        return tokenize_cells(counts, genes.ids(hvgs), list(cells.obs_names), settings, args.seed)

    train_tokens = tokens_of(sub)
    y = np.asarray([index[c] for c in sub.obs[LABEL_COL].astype(str)], dtype=np.int64)
    per_epoch = int(np.ceil(len(y) / params.batch_size))
    total = args.steps if args.stage == "overfit" else per_epoch
    model = build_model(
        genes.ckpt,
        n_cls=len(classes),
        dropout=params.dropout,
        do_mvc=False,
        use_flash_attn=params.checkpoint.use_flash_attn,
        trainable_prefixes=("cls_decoder.",),
    )
    ft = FineTuneSettings(
        lr=args.lr,
        batch_size=params.batch_size,
        total_steps=total,
        decay_every=total if args.stage == "overfit" else per_epoch,
        schedule_ratio=params.schedule_ratio,
        adam_eps=params.adam_eps,
        grad_clip=params.grad_clip,
        amp=params.amp,
        eval_batch_size=params.eval_batch_size,
        seed=args.seed,
    )
    start = time.perf_counter()
    result = fine_tune(model, genes.ckpt, train_tokens, y, ft, device)
    train_s = time.perf_counter() - start
    report: dict[str, Any] = {
        "stage": args.stage,
        "dataset": config.dataset.name,
        "n_train_cells": len(y),
        "n_classes": len(classes),
        "n_hvg": len(hvgs),
        "hvg_flavor": flavor,
        "mean_tokens_per_cell": float(np.mean([len(g) for g, _ in train_tokens])),
        "steps": total,
        "lr": args.lr,
        "train_s": train_s,
        "s_per_step": train_s / total,
        "history": result.history,
    }
    if args.stage == "overfit":
        logits = predict_logits(model, genes.ckpt, train_tokens, 64, device, params.amp)
        report["train_accuracy"] = float((logits.argmax(1) == y).mean())
        report["passed"] = report["train_accuracy"] == 1.0
    else:
        known = val.obs[LABEL_COL].astype(str)
        keep = known.isin(classes).to_numpy()
        val_sub = val[keep].copy()
        start = time.perf_counter()
        val_tokens = tokens_of(val_sub)
        logits = predict_logits(
            model, genes.ckpt, val_tokens, params.eval_batch_size, device, params.amp
        )
        report["val_predict_s"] = time.perf_counter() - start
        predicted = [classes[j] for j in logits.argmax(axis=1)]
        report["n_val_cells"] = int(val_sub.n_obs)
        report["val_macro_f1"] = macro_f1_on(val_sub.obs[LABEL_COL].astype(str).tolist(), predicted)
        report["val_majority_share"] = float(known[keep].value_counts(normalize=True).iloc[0])
        del model
        torch.cuda.empty_cache()
        embed_cfg = read_yaml_mapping(args.embed)["params"]
        embedder = _Embedder(
            CheckpointParams.model_validate(embed_cfg["checkpoint"]),
            EmbedSettings.model_validate({**embed_cfg["embedding"], "cache_dir": args.out / "emb"}),
            args.seed,
        )
        cells = train[: args.n_embed].copy()
        start = time.perf_counter()
        vectors = embedder.embed(cells)
        report["embed_s"] = time.perf_counter() - start
        report["embed_cells"] = int(cells.n_obs)
        report["embed_cells_per_s"] = cells.n_obs / report["embed_s"]
        report["embed_norm_range"] = [
            float(np.linalg.norm(vectors, axis=1).min()),
            float(np.linalg.norm(vectors, axis=1).max()),
        ]
    report["peak_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
    report["peak_memory_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Smallest scGPT runs before the benchmark.")
    parser.add_argument("--stage", choices=["overfit", "subset"], required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="dataset YAML")
    parser.add_argument("--finetune", type=Path, required=True, help="scgpt_finetune.yaml")
    parser.add_argument("--embed", type=Path, required=True, help="scgpt_knn.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=["ood", "iid"], default="ood")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=200, help="overfit stage only")
    parser.add_argument("--n-train", type=int, default=1000, help="subset stage only")
    parser.add_argument("--n-embed", type=int, default=2000, help="subset stage only")
    parser.add_argument("--out", type=Path, default=Path("results/smoke_scgpt"))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    report = run_stage(args)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{report['dataset']}__{args.split}__{args.stage}__seed{args.seed}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if k != "history"}
    logger.info("wrote %s: %s", path, json.dumps(summary))


if __name__ == "__main__":
    main()
