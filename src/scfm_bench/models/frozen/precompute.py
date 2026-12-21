"""Fill and seal the scGPT or Geneformer embedding cache of one dataset (Stage 9d).

In v1.0 the head runs of these two models computed missing embeddings themselves, which
needs one run at a time. Here the same embedder is called once, alone, on every cell of
the dataset, so that the head runs find a complete cache and only read it. Runs in the
model's own environment:

  python -m scfm_bench.models.frozen.precompute --model configs/models/scgpt_knn.yaml \
      --dataset configs/runs/d4-pbmc.dataset.yaml --seed 0

The label column is dropped before the embedder sees the cells.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata as ad

from scfm_bench.config import H5adDatasetConfig, read_yaml_mapping
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.models.frozen.seal import seal, seal_name

logger = logging.getLogger(__name__)


def _embedder(kind: str, params: dict[str, Any], seed: int) -> tuple[str, Any, int | None]:
    """(family, embedder, the seed if embeddings depend on it)."""
    if kind.startswith("scgpt_"):
        from scfm_bench.models.scgpt.models import CheckpointParams, EmbedSettings, _Embedder

        ckpt = CheckpointParams.model_validate(params["checkpoint"])
        settings = EmbedSettings.model_validate(params["embedding"])
        return "scgpt", _Embedder(ckpt, settings, seed), seed
    if kind.startswith("geneformer_"):
        from scfm_bench.models.geneformer.models import (
            GeneformerCheckpoint,
            GeneformerEmbedder,
            GeneformerEmbedSettings,
        )

        gf_ckpt = GeneformerCheckpoint.model_validate(params["checkpoint"])
        gf_settings = GeneformerEmbedSettings.model_validate(params["embedding"])
        return "geneformer", GeneformerEmbedder(gf_ckpt, gf_settings), None
    raise ValueError(f"model kind {kind!r} has no embedding step here")


def precompute(model: Path, dataset: Path, seed: int) -> dict[str, Any]:
    """Embed every cell of the dataset that the cache lacks, then seal the cache."""
    config = read_yaml_mapping(model)
    data = H5adDatasetConfig.model_validate(read_yaml_mapping(dataset))
    adata = ad.read_h5ad(data.path)
    del adata.obs[LABEL_COL]
    family, embedder, key_seed = _embedder(str(config["kind"]), config["params"], seed)
    embedder.embed(adata)
    name = seal_name(family, data.path.stem, key_seed)
    record = seal(name, Path(embedder.info["cache_dir"]), [str(b) for b in adata.obs_names])
    return {**record, **{k: embedder.info[k] for k in ("embed_s", "cells_embedded")}}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fill and seal a scGPT or Geneformer cache.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(json.dumps(precompute(args.model, args.dataset, args.seed), indent=2))


if __name__ == "__main__":
    main()
