import numpy as np
import pytest
from anndata import AnnData

from scfm_bench.config import SyntheticDatasetConfig
from scfm_bench.data.schema import DONOR_COL, LABEL_COL, validate_adata
from scfm_bench.data.synthetic import make_synthetic_adata, make_synthetic_ood_split
from scfm_bench.provenance import adata_sha256


def test_fixture_is_500_cells_and_schema_valid(
    adata: AnnData, dataset_config: SyntheticDatasetConfig
) -> None:
    assert adata.n_obs == 500
    assert adata.n_vars == dataset_config.n_genes
    assert adata.obs[LABEL_COL].nunique() == dataset_config.n_classes
    assert adata.obs[DONOR_COL].nunique() == dataset_config.n_donors
    validate_adata(adata)


def test_same_config_gives_identical_data(dataset_config: SyntheticDatasetConfig) -> None:
    assert adata_sha256(make_synthetic_adata(dataset_config)) == adata_sha256(
        make_synthetic_adata(dataset_config)
    )


def test_different_seed_gives_different_data(dataset_config: SyntheticDatasetConfig) -> None:
    other = dataset_config.model_copy(update={"seed": dataset_config.seed + 1})
    assert adata_sha256(make_synthetic_adata(other)) != adata_sha256(
        make_synthetic_adata(dataset_config)
    )


def test_marker_genes_carry_class_signal(
    adata: AnnData, dataset_config: SyntheticDatasetConfig
) -> None:
    """Each class should express its own gene block above the other blocks."""
    blocks = np.array_split(np.arange(adata.n_vars), dataset_config.n_classes)
    counts = adata.layers["counts"].toarray()
    for c, genes in enumerate(blocks):
        cells = (adata.obs[LABEL_COL] == f"type_{c}").to_numpy()
        other_genes = np.setdiff1d(np.arange(adata.n_vars), genes)
        assert counts[np.ix_(cells, genes)].mean() > 3 * counts[np.ix_(cells, other_genes)].mean()


@pytest.mark.parametrize("seed", range(5))
def test_ood_split_holds_out_whole_donors(
    dataset_config: SyntheticDatasetConfig, seed: int
) -> None:
    adata = make_synthetic_adata(dataset_config.model_copy(update={"seed": seed}))
    split = make_synthetic_ood_split(adata)
    donors = {
        side: set(adata.obs.loc[list(barcodes), DONOR_COL])
        for side, barcodes in (("train", split.train), ("val", split.val), ("test", split.test))
    }
    assert not donors["train"] & donors["test"]
    assert not donors["train"] & donors["val"]
    assert not donors["val"] & donors["test"]
    assert len(split.train) + len(split.val) + len(split.test) == adata.n_obs


def test_ood_split_needs_three_donors(adata: AnnData) -> None:
    two_donors = adata[adata.obs[DONOR_COL].isin(["donor_0", "donor_1"])].copy()
    with pytest.raises(ValueError, match="at least 3 donors"):
        make_synthetic_ood_split(two_donors)
