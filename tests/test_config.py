from pathlib import Path

import pytest
import yaml

from scfm_bench.config import ConfigError, RunConfig, load_run_config

DATASET = {
    "name": "synthetic",
    "kind": "synthetic",
    "n_cells": 50,
    "n_genes": 10,
    "n_classes": 2,
    "n_donors": 3,
    "seed": 0,
}
MODEL = {"name": "majority", "kind": "majority"}
RUN = {"dataset": "dataset.yaml", "model": "model.yaml", "split": "ood", "regime": "scratch"}


def _write(tmp_path: Path, run: object = RUN, dataset: object = DATASET) -> Path:
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(run))
    return path


def test_smoke_config_loads(smoke_config: RunConfig) -> None:
    assert smoke_config.dataset.n_cells == 500
    assert smoke_config.model.kind == "majority"
    assert smoke_config.k is None


def test_valid_config_loads_and_hash_is_stable(tmp_path: Path) -> None:
    config = load_run_config(_write(tmp_path))
    assert config.sha256() == load_run_config(_write(tmp_path)).sha256()
    changed = load_run_config(_write(tmp_path, dataset={**DATASET, "seed": 1}))
    assert changed.sha256() != config.sha256()


@pytest.mark.parametrize(
    ("run", "dataset", "message"),
    [
        ({**RUN, "typo_key": 1}, DATASET, "typo_key"),
        ({**RUN, "split": "random"}, DATASET, "split"),
        ({**RUN, "k": 0}, DATASET, "k"),
        (RUN, {**DATASET, "n_donors": 2}, "n_donors"),
        (RUN, {**DATASET, "name": "has/slash"}, "name"),
        ({**RUN, "dataset": "absent.yaml"}, DATASET, "config file not found"),
        ({**RUN, "model": 7}, DATASET, "'model' must be a path"),
        (["not", "a", "mapping"], DATASET, "expected a YAML mapping"),
    ],
)
def test_invalid_config_is_rejected(
    tmp_path: Path, run: object, dataset: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_run_config(_write(tmp_path, run=run, dataset=dataset))


def test_missing_run_config_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_run_config(tmp_path / "absent.yaml")
