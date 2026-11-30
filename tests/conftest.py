from pathlib import Path

import pytest
from anndata import AnnData

from scfm_bench.config import RunConfig, SyntheticDatasetConfig, load_run_config
from scfm_bench.data.synthetic import make_synthetic_adata

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = REPO_ROOT / "configs" / "smoke.yaml"


@pytest.fixture(scope="session")
def smoke_config() -> RunConfig:
    return load_run_config(SMOKE_CONFIG)


@pytest.fixture(scope="session")
def dataset_config(smoke_config: RunConfig) -> SyntheticDatasetConfig:
    return smoke_config.dataset


@pytest.fixture
def adata(dataset_config: SyntheticDatasetConfig) -> AnnData:
    return make_synthetic_adata(dataset_config)
