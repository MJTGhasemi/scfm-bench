import numpy as np
import pytest
from anndata import AnnData

from scfm_bench.data.schema import LABEL_COL, SchemaError, validate_adata


def test_missing_obs_column_fails(adata: AnnData) -> None:
    del adata.obs["donor"]
    with pytest.raises(SchemaError, match="missing column 'donor'"):
        validate_adata(adata)


def test_missing_var_column_fails(adata: AnnData) -> None:
    del adata.var["ensembl_id"]
    with pytest.raises(SchemaError, match="missing column 'ensembl_id'"):
        validate_adata(adata)


def test_null_label_fails(adata: AnnData) -> None:
    adata.obs[LABEL_COL] = adata.obs[LABEL_COL].astype(object)
    adata.obs.iloc[0, adata.obs.columns.get_loc(LABEL_COL)] = None
    with pytest.raises(SchemaError, match="1 null values"):
        validate_adata(adata)


def test_missing_labels_allowed_only_when_not_required(adata: AnnData) -> None:
    del adata.obs[LABEL_COL]
    validate_adata(adata, require_labels=False)
    with pytest.raises(SchemaError, match="missing column 'cell_type'"):
        validate_adata(adata)


def test_duplicated_barcodes_fail(adata: AnnData) -> None:
    names = adata.obs_names.to_numpy().copy()
    names[1] = names[0]
    adata.obs_names = names
    with pytest.raises(SchemaError, match="barcodes must be unique"):
        validate_adata(adata)


def test_missing_counts_layer_fails(adata: AnnData) -> None:
    del adata.layers["counts"]
    with pytest.raises(SchemaError, match="missing 'counts'"):
        validate_adata(adata)


@pytest.mark.parametrize(
    ("bad_value", "message"), [(-1.0, "non-negative"), (0.5, "must be integers")]
)
def test_invalid_counts_fail(adata: AnnData, bad_value: float, message: str) -> None:
    for as_dense in (False, True):
        counts = adata.layers["counts"].astype(np.float64)
        counts.data[0] = bad_value
        adata.layers["counts"] = counts.toarray() if as_dense else counts
        with pytest.raises(SchemaError, match=message):
            validate_adata(adata)
