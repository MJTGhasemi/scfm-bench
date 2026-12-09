"""Follow-up (c): Geneformer kNN on D1, raw against unit-length embeddings.

Usage: python -m scfm_bench.analysis.gf_knn_diag [--out results/analysis/gf_knn_diag.json]

Training and validation cells only (docs/DECISIONS.md, Stage 7): no test cell's embedding
or label is read. For the OOD and IID splits of D1, the cached Geneformer embeddings of the
training and validation cells are read from the benchmark's cache (read only), and:
- the kNN head of the benchmark (10 neighbours, uniform vote, Euclidean) is fitted on the
  training cells on raw and on unit-length embeddings and scored on the validation cells
  by macro-F1 over the validation classes;
- on training cells, the raw embedding norm is related to total counts and detected genes
  (Spearman), and its median is given per class.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
from scipy import sparse, stats

from scfm_bench.eval import metrics
from scfm_bench.models.geneformer.models import knn_head, unit_length
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache
from scfm_bench.splits.files import read_split

logger = logging.getLogger(__name__)

DATASET = "d1-pancreas"
CACHE_ROOT = Path("results/cache/geneformer_emb")
N_NEIGHBORS = 10


def _cache_for(barcodes: Sequence[str]) -> EmbeddingCache:
    for key_dir in sorted(p for p in CACHE_ROOT.iterdir() if p.is_dir()):
        cache = EmbeddingCache(CACHE_ROOT, key_dir.name)
        if not cache.missing(barcodes[:50]):
            return cache
    raise ValueError(f"no Geneformer cache under {CACHE_ROOT} holds the {DATASET} cells")


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    labels, true, pred = metrics.encode_labels(list(y_true), list(y_pred))
    present = np.unique(true)
    return metrics.macro_f1(metrics.confusion_matrix(true, pred, len(labels)), present)


def diagnose() -> dict[str, Any]:
    adata = ad.read_h5ad(Path("data/processed") / f"{DATASET}.h5ad")
    counts = adata.layers["counts"]
    total = np.asarray(counts.sum(axis=1)).ravel()
    binary = sparse.csr_matrix(counts) > 0
    detected = np.asarray(binary.sum(axis=1)).ravel()
    position = {b: i for i, b in enumerate(adata.obs_names)}
    labels = adata.obs["cell_type"].astype(str)
    out: dict[str, Any] = {"dataset": DATASET, "n_neighbors": N_NEIGHBORS, "splits": {}}
    for split_name in ("ood", "iid"):
        split = read_split(Path("data/splits") / DATASET, split_name)
        cache = _cache_for(list(split.train))
        train = np.asarray(cache.lookup(list(split.train)), dtype=np.float64)
        val = np.asarray(cache.lookup(list(split.val)), dtype=np.float64)
        y_train = labels.loc[list(split.train)].tolist()
        y_val = labels.loc[list(split.val)].tolist()
        scores = {}
        for name, (a, b) in {
            "raw": (train, val),
            "unit_length": (unit_length(train), unit_length(val)),
        }.items():
            head = knn_head(a, y_train, N_NEIGHBORS, None)
            scores[name] = _macro_f1(y_val, head.predict(b).tolist())
        norms = np.linalg.norm(train, axis=1)
        idx = [position[b] for b in split.train]
        per_class = {
            cls: float(np.median(norms[np.asarray(y_train) == cls])) for cls in sorted(set(y_train))
        }
        out["splits"][split_name] = {
            "n_train": len(y_train),
            "n_val": len(y_val),
            "val_macro_f1": scores,
            "train_norm": {
                "median": float(np.median(norms)),
                "p05": float(np.quantile(norms, 0.05)),
                "p95": float(np.quantile(norms, 0.95)),
                "spearman_total_counts": float(stats.spearmanr(norms, total[idx]).statistic),
                "spearman_detected_genes": float(stats.spearmanr(norms, detected[idx]).statistic),
                "median_by_class": per_class,
            },
            "val_norm_median": float(np.median(np.linalg.norm(val, axis=1))),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Geneformer kNN diagnosis on D1 (train/val).")
    parser.add_argument("--out", type=Path, default=Path("results/analysis/gf_knn_diag.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = diagnose()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
