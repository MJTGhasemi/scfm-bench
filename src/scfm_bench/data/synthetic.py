"""Deterministic synthetic dataset used by tests, CI and the smoke run.

It follows the common schema so the pipeline can be exercised without real data.
It carries no biology; scores on it mean nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from scfm_bench.config import SyntheticDatasetConfig
from scfm_bench.data.schema import BATCH_COL, COUNTS_LAYER, DONOR_COL, LABEL_COL, validate_adata
from scfm_bench.splits.split import Split

_BASE_RATE = 0.5
_MARKER_FOLD = 8.0
_DONOR_SIGMA = 0.2


def make_synthetic_adata(cfg: SyntheticDatasetConfig) -> AnnData:
    """Generate Poisson counts with class marker genes and a per-donor gene effect.

    Each class up-regulates its own block of genes; class sizes are imbalanced so a
    majority class exists. Each donor belongs to one of two batches.

    Returns:
        A schema-valid AnnData, identical for identical `cfg`.
    """
    rng = np.random.default_rng(cfg.seed)
    class_weights = np.arange(cfg.n_classes, 0, -1, dtype=float)
    class_idx = rng.choice(cfg.n_classes, size=cfg.n_cells, p=class_weights / class_weights.sum())
    donor_idx = rng.integers(0, cfg.n_donors, size=cfg.n_cells)

    class_rates = np.full((cfg.n_classes, cfg.n_genes), _BASE_RATE)
    for c, genes in enumerate(np.array_split(np.arange(cfg.n_genes), cfg.n_classes)):
        class_rates[c, genes] *= _MARKER_FOLD
    donor_effect = np.exp(rng.normal(0.0, _DONOR_SIGMA, size=(cfg.n_donors, cfg.n_genes)))
    counts = sparse.csr_matrix(
        rng.poisson(class_rates[class_idx] * donor_effect[donor_idx]).astype(np.int32)
    )

    obs = pd.DataFrame(
        {
            LABEL_COL: [f"type_{c}" for c in class_idx],
            DONOR_COL: [f"donor_{d}" for d in donor_idx],
            BATCH_COL: [f"batch_{d % 2}" for d in donor_idx],
        },
        index=pd.Index([f"SYN-{i:06d}" for i in range(cfg.n_cells)], name="barcode"),
    )
    var = pd.DataFrame(
        {
            "gene_symbol": [f"SYNGENE{g}" for g in range(cfg.n_genes)],
            "ensembl_id": [f"SYNENSG{g:011d}" for g in range(cfg.n_genes)],
        },
        index=pd.Index([f"SYNGENE{g}" for g in range(cfg.n_genes)], name="gene"),
    )
    adata = AnnData(X=counts.copy(), obs=obs, var=var, layers={COUNTS_LAYER: counts})
    validate_adata(adata)
    return adata


def make_synthetic_ood_split(adata: AnnData) -> Split:
    """Hold out whole donors: the last donor (sorted) is test, the one before it is val.

    Raises:
        ValueError: if fewer than three donors are present.
    """
    donors = sorted(adata.obs[DONOR_COL].unique())
    if len(donors) < 3:
        raise ValueError(f"need at least 3 donors for train/val/test, found {len(donors)}")
    donor_of = adata.obs[DONOR_COL]

    def barcodes(mask: pd.Series) -> tuple[str, ...]:
        return tuple(adata.obs_names[mask.to_numpy()])

    return Split(
        name="ood",
        train=barcodes(donor_of.isin(donors[:-2])),
        val=barcodes(donor_of == donors[-2]),
        test=barcodes(donor_of == donors[-1]),
    )
