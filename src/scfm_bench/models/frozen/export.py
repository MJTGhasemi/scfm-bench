"""Write a dataset's cells, without labels, for an embedding step (benchmark environment).

  python -m scfm_bench.models.frozen.export --dataset configs/runs/d4-pbmc.dataset.yaml \
      --out /root/embed_inputs/d4-pbmc.npz [--split ood --sides train val]

Without `--split` every cell is written. With it, only the named sides of that split are:
the smoke uses `--sides train val`, so no test cell reaches it.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
from anndata import AnnData
from scipy import sparse

from scfm_bench.config import H5adDatasetConfig, read_yaml_mapping
from scfm_bench.data.schema import BATCH_COL, COUNTS_LAYER
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.splits.files import read_split

logger = logging.getLogger(__name__)


def embed_input(adata: AnnData, dataset: str) -> EmbedInput:
    """`adata`'s counts, gene names, barcodes and batches."""
    return EmbedInput(
        dataset=dataset,
        barcodes=[str(b) for b in adata.obs_names],
        batches=[str(b) for b in adata.obs[BATCH_COL]],
        symbols=adata.var["gene_symbol"].astype(str).tolist(),
        ensembl_ids=adata.var["ensembl_id"].astype(str).tolist(),
        counts=sparse.csr_matrix(adata.layers[COUNTS_LAYER]),
    )


def source_dataset(config: H5adDatasetConfig) -> str:
    """The processed dataset's name: the D1-donor folds all read the D1 file."""
    return config.path.stem


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Export cells for an embedding step.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["ood", "iid"])
    parser.add_argument("--sides", nargs="+", choices=["train", "val", "test"])
    args = parser.parse_args(argv)
    if (args.split is None) != (args.sides is None):
        parser.error("--split and --sides go together")
    config = H5adDatasetConfig.model_validate(read_yaml_mapping(args.dataset))
    adata = ad.read_h5ad(config.path)
    if args.split is not None:
        split = read_split(config.splits_dir, args.split)
        adata = adata[[b for side in args.sides for b in getattr(split, side)]]
    cells = embed_input(adata, source_dataset(config))
    cells.save(args.out)
    logger.info("wrote %d cells of %s to %s", len(cells.barcodes), cells.dataset, args.out)


if __name__ == "__main__":
    main()
