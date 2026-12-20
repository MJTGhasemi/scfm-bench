from pathlib import Path

import pytest
from anndata import AnnData

from scfm_bench.config import RunConfig, SyntheticDatasetConfig, load_run_config
from scfm_bench.data.schema import DONOR_COL
from scfm_bench.data.synthetic import make_synthetic_adata
from scfm_bench.provenance import adata_sha256
from scfm_bench.splits.build import plan_dataset, plan_files, plan_shift, shift_files
from scfm_bench.splits.files import write_frozen
from scfm_bench.splits.spec import SplitsConfig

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


NAME = "fixture"


def splits_config(tmp_path: Path, val_donor: str = "donor_3") -> SplitsConfig:
    ood = {
        "description": "Hold out donor_4.",
        "test": {"col": DONOR_COL, "groups": ["donor_4"]},
        "val": {"col": DONOR_COL, "groups": [val_donor]},
        "report_test_by": "batch",
    }
    alternative = {**ood, "test": {"col": DONOR_COL, "groups": ["donor_0"]}}
    return SplitsConfig.model_validate(
        {
            "processed_dir": tmp_path,
            "manifest_path": tmp_path / "manifest.json",
            "splits_dir": tmp_path / "splits",
            "docs_path": tmp_path / "splits.md",
            "iid": {"val_fraction": 0.1, "test_fraction": 0.2, "seed": 0},
            "fewshot": {"ks": [5, 10, 100], "seeds": [0, 1]},
            "min_train_cells_per_class": 10,
            "small_test_class": 20,
            "datasets": [{"name": NAME, "ood": ood, "alternatives": {"other": alternative}}],
        }
    )


@pytest.fixture
def frozen(adata: AnnData, tmp_path: Path) -> tuple[RunConfig, SplitsConfig, Path]:
    """The synthetic fixture written as an h5ad with frozen splits, plus a run config."""
    config = splits_config(tmp_path)
    plan = plan_dataset(config, config.datasets[0], adata.obs, adata_sha256(adata))
    directory = config.splits_dir / NAME
    assert write_frozen(directory, plan_files(config, plan))
    path = tmp_path / f"{NAME}.h5ad"
    adata.write_h5ad(path)
    run_config = RunConfig.model_validate(
        {
            "dataset": {"name": NAME, "kind": "h5ad", "path": path, "splits_dir": directory},
            "model": {"name": "majority", "kind": "majority"},
            "split": "ood",
            "regime": "scratch",
        }
    )
    return run_config, config, directory


SHIFT = {
    "name": "fixture-shift",
    "dataset": NAME,
    "directory": "fixture-shift/f1",
    "description": "Train on donors 0 and 1, validate on 2; two test groups.",
    "col": DONOR_COL,
    "train": ["donor_0", "donor_1"],
    "val": ["donor_2"],
    "test": {"near": ["donor_3"], "far": ["donor_4"]},
}


def shift_config(tmp_path: Path, **changes: object) -> SplitsConfig:
    """The fixture's split config with one split that has two test groups."""
    base = splits_config(tmp_path).model_dump(mode="json")
    return SplitsConfig.model_validate({**base, "shift_splits": [{**SHIFT, **changes}]})


@pytest.fixture
def frozen_shift(adata: AnnData, tmp_path: Path) -> tuple[RunConfig, Path]:
    """The synthetic fixture with a frozen split of two test groups, plus a run config."""
    config = shift_config(tmp_path)
    spec = config.shift_splits[0]
    plan = plan_shift(config, spec, adata.obs, adata_sha256(adata))
    directory = config.splits_dir / spec.directory
    assert write_frozen(directory, shift_files(config, plan))
    path = tmp_path / f"{NAME}.h5ad"
    adata.write_h5ad(path)
    run_config = RunConfig.model_validate(
        {
            "dataset": {"name": spec.name, "kind": "h5ad", "path": path, "splits_dir": directory},
            "model": {"name": "majority", "kind": "majority"},
            "split": "ood",
            "regime": "scratch",
        }
    )
    return run_config, directory
