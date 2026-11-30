"""The common AnnData schema every dataset must satisfy before a model sees it."""

from __future__ import annotations

import numpy as np
from anndata import AnnData
from scipy import sparse

LABEL_COL = "cell_type"
DONOR_COL = "donor"
BATCH_COL = "batch"
REQUIRED_OBS = (LABEL_COL, DONOR_COL, BATCH_COL)
REQUIRED_VAR = ("gene_symbol", "ensembl_id")
COUNTS_LAYER = "counts"


class SchemaError(ValueError):
    """Raised when an AnnData object violates the common schema."""


def validate_adata(adata: AnnData, *, require_labels: bool = True) -> None:
    """Check `adata` against the common schema.

    Args:
        adata: cells by genes, raw counts in `layers["counts"]`.
        require_labels: set False for label-stripped data handed to `predict`.

    Raises:
        SchemaError: naming the first violation found (missing column or layer,
            duplicated barcode or gene, null label, negative or non-integer count).
    """
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise SchemaError(f"expected a non-empty matrix, found shape {adata.shape}")

    required_obs = REQUIRED_OBS if require_labels else (DONOR_COL, BATCH_COL)
    for col in required_obs:
        if col not in adata.obs.columns:
            raise SchemaError(f"obs is missing column {col!r}; found {list(adata.obs.columns)}")
        n_null = int(adata.obs[col].isna().sum())
        if n_null:
            raise SchemaError(f"obs[{col!r}] has {n_null} null values; expected none")
    for col in REQUIRED_VAR:
        if col not in adata.var.columns:
            raise SchemaError(f"var is missing column {col!r}; found {list(adata.var.columns)}")

    if not adata.obs_names.is_unique:
        dupes = adata.obs_names[adata.obs_names.duplicated()].unique()[:3].tolist()
        raise SchemaError(f"barcodes must be unique; duplicated examples: {dupes}")
    if not adata.var_names.is_unique:
        dupes = adata.var_names[adata.var_names.duplicated()].unique()[:3].tolist()
        raise SchemaError(f"gene names must be unique; duplicated examples: {dupes}")

    if COUNTS_LAYER not in adata.layers:
        raise SchemaError(
            f"layers is missing {COUNTS_LAYER!r} (raw counts); found {list(adata.layers.keys())}"
        )
    counts = adata.layers[COUNTS_LAYER]
    # Checked through a flag because scipy-stubs' narrowed sparse type exposes neither
    # `.data` nor `.tocsr()`.
    is_sparse = sparse.issparse(counts)
    values = counts.tocsr().data if is_sparse else np.asarray(counts)
    if values.size and float(values.min()) < 0:
        raise SchemaError(f"raw counts must be non-negative; found minimum {values.min()}")
    if not np.array_equal(values, np.round(values)):
        raise SchemaError("raw counts must be integers; found fractional values")
