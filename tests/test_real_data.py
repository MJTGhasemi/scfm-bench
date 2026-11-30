"""Stage 1 acceptance checks on the real processed datasets.

Excluded from the default test run and from CI (they need `data/`); `make data` runs
them after the build.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from scfm_bench.data.cards import card_path
from scfm_bench.data.manifest import DatasetRecord, read_manifest
from scfm_bench.data.schema import COUNTS_LAYER, LABEL_COL, validate_adata
from scfm_bench.data.spec import DataConfig, load_data_config
from scfm_bench.provenance import adata_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_data_config(REPO_ROOT / "configs" / "data.yaml")
NAMES = [dataset.name for dataset in CONFIG.datasets]

pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def config() -> DataConfig:
    return CONFIG


@pytest.fixture(scope="module", params=NAMES)
def built(request: pytest.FixtureRequest) -> tuple[ad.AnnData, DatasetRecord]:
    name = request.param
    manifest = read_manifest(REPO_ROOT / CONFIG.manifest_path)
    assert name in manifest.datasets, f"{name} is not in the manifest; run `make data`"
    return ad.read_h5ad(REPO_ROOT / CONFIG.processed_path(name)), manifest.datasets[name]


def test_raw_counts_are_non_negative_integers(built: tuple[ad.AnnData, DatasetRecord]) -> None:
    adata, _ = built
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER])
    assert np.issubdtype(counts.dtype, np.integer)
    assert counts.data.min() >= 1  # stored entries; zeros are implicit
    assert (np.asarray(counts.sum(axis=1)).ravel() > 0).all()
    validate_adata(adata)


def test_no_duplicated_barcodes(built: tuple[ad.AnnData, DatasetRecord]) -> None:
    adata, _ = built
    assert adata.obs_names.is_unique
    assert adata.var_names.is_unique


def test_gene_id_mapping_coverage_is_reported(built: tuple[ad.AnnData, DatasetRecord]) -> None:
    adata, record = built
    coverage = record.gene_coverage
    assert coverage.n_genes == adata.n_vars
    assert coverage.n_with_ensembl_id == int((adata.var["ensembl_id"].astype(str) != "").sum())
    assert coverage.n_with_gene_symbol == int((adata.var["gene_symbol"].astype(str) != "").sum())
    assert 0 < coverage.share_counts_with_ensembl_id <= 1
    assert 0 < coverage.share_counts_with_gene_symbol <= 1


def test_plan_rules_hold(built: tuple[ad.AnnData, DatasetRecord], config: DataConfig) -> None:
    adata, record = built
    assert adata.n_obs <= config.max_cells
    assert adata.obs[LABEL_COL].value_counts().min() >= config.min_cells_per_type
    kept_groups = [group for group in record.count_groups if not group.action.startswith("dropped")]
    assert sum(group.n_cells for group in kept_groups) >= adata.n_obs
    assert all(group.action != "dropped_normalized" for group in record.count_groups), (
        "a group was auto-detected as normalized; it must be reviewed and listed in the config"
    )


def test_manifest_matches_the_file_and_the_config(
    built: tuple[ad.AnnData, DatasetRecord], config: DataConfig
) -> None:
    adata, record = built
    spec = config.dataset(record.name)
    assert record.data_sha256 == adata_sha256(adata)
    assert record.build_sha256 == config.build_sha256(record.name)
    assert (record.n_cells, record.n_genes) == adata.shape
    assert [source.sha256 for source in record.sources] == [s.sha256 for s in spec.sources]
    assert all(source.downloaded_at_utc for source in record.sources)
    card = card_path(REPO_ROOT / "docs", record.name).read_text()
    assert record.data_sha256 in card
