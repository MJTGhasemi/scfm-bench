from pathlib import Path

import pytest
import yaml

from scfm_bench import grid, runner
from scfm_bench.config import ConfigError, RunConfig
from scfm_bench.provenance import RunRecord
from scfm_bench.splits.spec import SplitsConfig

from .conftest import REPO_ROOT
from .test_baselines import PARAMS


def _experiment(tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]) -> Path:
    dataset = frozen[0].dataset.model_dump(mode="json")
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    for name, kind in (("pca-knn", "pca_knn"), ("lr", "lr")):
        model = {"name": name, "kind": kind, "params": PARAMS[kind]}
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(model))
    experiment = {
        "results_dir": str(tmp_path / "runs"),
        "regime": "scratch",
        "datasets": [str(tmp_path / "dataset.yaml")],
        "models": [str(tmp_path / "pca-knn.yaml"), str(tmp_path / "lr.yaml")],
        "seeds": [0, 1],
        "splits": ["ood", "iid"],
        "fewshot": {"split": "ood", "ks": [5, 10]},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(experiment))
    return path


def test_plan_lists_the_whole_grid_with_full_data_runs_first(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = grid.plan_runs(experiment)

    # 2 models x 2 seeds x (2 full-data splits + 2 few-shot k).
    assert len(runs) == 16
    assert len({runner.make_run_id(r.config, r.seed) for r in runs}) == 16
    first_model_seed = [(r.config.split, r.config.k) for r in runs[:4]]
    assert first_model_seed == [("ood", None), ("iid", None), ("ood", 5), ("ood", 10)]
    assert all(r.config.split == "ood" for r in runs if r.config.k is not None)

    only = grid.plan_runs(experiment, models=["lr"])
    assert len(only) == 8
    assert {r.config.model.name for r in only} == {"lr"}
    with pytest.raises(ConfigError, match=r"unknown model \['nope'\]"):
        grid.plan_runs(experiment, models=["nope"])
    with pytest.raises(ConfigError, match=r"unknown dataset \['d9'\]"):
        grid.plan_runs(experiment, datasets=["d9"])


def test_the_real_experiment_config_plans_the_stage_4_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)  # the experiment's paths are relative to the repo root
    experiment = grid.load_experiment(Path("configs/experiment.yaml"))
    # Planning reads only YAML files, so this needs no data.
    runs = grid.plan_runs(experiment, datasets=["d1-pancreas"])
    # 5 models x 5 seeds x (2 full-data splits + 5 few-shot k) for one dataset.
    assert len(runs) == 175
    assert len(grid.plan_runs(experiment)) == 3 * 175
    assert {r.config.model.name for r in runs} == {"lr", "pca-knn", "mlp", "lightgbm", "scvi-lr"}
    assert experiment.seeds == [0, 1, 2, 3, 4]
    assert experiment.fewshot.ks == [5, 10, 25, 50, 100]


def test_grid_runs_each_cell_in_its_own_process_and_resumes(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = [r for r in grid.plan_runs(experiment, models=["pca-knn"]) if r.seed == 0][:3]

    assert grid.run_grid(runs, experiment.results_dir) == (3, 0)
    assert grid.run_grid(runs, experiment.results_dir) == (0, 3)

    few_shot = experiment.results_dir / runner.make_run_id(runs[2].config, 0)
    record = RunRecord.model_validate_json((few_shot / runner.RUN_RECORD_FILE).read_text())
    assert record.concurrent_jobs == 1
    assert record.k == 5
    assert record.hyperparameters_from == runner.make_run_id(runs[0].config, 0)


def test_chains_keep_few_shot_runs_behind_their_full_data_run(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = grid.plan_runs(experiment)
    found = grid.chains(list(reversed(runs)))  # even when few-shot runs are listed first

    # Per model and seed: one chain for OOD (full data, then its two k) and one for IID.
    assert len(found) == 8
    assert sorted(len(chain) for chain in found) == [1, 1, 1, 1, 3, 3, 3, 3]
    assert sum(len(chain) for chain in found) == len(runs)
    for chain in found:
        assert chain[0].config.k is None
        assert all(run.config.k is not None for run in chain[1:])
        assert len({(r.config.model.name, r.config.split, r.seed) for r in chain}) == 1


def test_parallel_grid_runs_everything_and_records_contended_timings(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = [r for r in grid.plan_runs(experiment, models=["pca-knn"]) if r.seed == 0]

    assert grid.run_grid(runs, experiment.results_dir, jobs=3) == (4, 0)
    assert grid.run_grid(runs, experiment.results_dir, jobs=3) == (0, 4)
    for planned in runs:
        run_dir = experiment.results_dir / runner.make_run_id(planned.config, 0)
        record = RunRecord.model_validate_json((run_dir / runner.RUN_RECORD_FILE).read_text())
        assert record.concurrent_jobs == 3
        if planned.config.k is not None:
            assert record.hyperparameters_from is not None
    with pytest.raises(ValueError, match="jobs must be at least 1"):
        grid.run_grid(runs, experiment.results_dir, jobs=0)


def test_convergence_table_counts_fits_at_the_iteration_cap(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    from scfm_bench.report.convergence import convergence_table

    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = [r for r in grid.plan_runs(experiment, models=["lr"]) if r.seed == 0][:3]
    grid.run_grid(runs, experiment.results_dir)

    table = convergence_table(experiment.results_dir).set_index(["training data", "solver"])
    # Two full-data runs (OOD, IID), each with 4 lbfgs and 4 saga candidates; the saga cap
    # of 30 iterations in the test parameters is always reached.
    assert table.loc[("full", "saga"), "fits"] == 8
    assert table.loc[("full", "saga"), "fits at the cap"] == 8
    assert table.loc[("full", "lbfgs"), "fits"] == 8
    assert table.loc[("full", "lbfgs"), "fits at the cap"] == 0
    assert table.loc["few-shot", "fits"].sum() == 1
    assert int(table["iteration cap"].max()) == 200


def test_grid_stops_at_the_first_failed_run(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = [r for r in grid.plan_runs(experiment, models=["pca-knn"]) if r.seed == 0]
    few_shot_first = [runs[2], runs[0]]  # the few-shot run has no full-data run to read

    with pytest.raises(RuntimeError, match="failed with exit code 1; the grid stops here"):
        grid.run_grid(few_shot_first, experiment.results_dir)
    assert not experiment.results_dir.exists() or not list(experiment.results_dir.iterdir())


def test_the_stage_9_config_plans_block_a(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    experiment = grid.load_experiment(Path("configs/experiment_stage9_baselines.yaml"))
    runs = grid.plan_runs(experiment)
    # 5 models x 5 splits x (full data + 5 few-shot k) x 5 seeds; B0 adds 5 for 755.
    assert len(runs) == 750
    assert len({runner.make_run_id(r.config, r.seed) for r in runs}) == 750
    splits = {r.config.dataset.name for r in runs}
    assert splits == {"d1-donor-f1", "d1-donor-f2", "d1-donor-f3", "d1-donor-f4", "d4-pbmc"}
    assert {r.config.split for r in runs} == {"ood"}
    assert {r.config.model.name for r in runs} == {"lr", "pca-knn", "mlp", "lightgbm", "scvi-lr"}
    # The models are the v1.0 ones, unchanged: the same resolved model config as in v1.0.
    v1 = grid.plan_runs(grid.load_experiment(Path("configs/experiment.yaml")))
    assert {r.config.model.name: r.config.model for r in runs} == {
        r.config.model.name: r.config.model for r in v1
    }
    majority = sorted(Path("configs/runs").glob("majority_d1-donor-f*.yaml"))
    assert len(majority) == 4
    assert Path("configs/runs/majority_d4-pbmc.yaml").is_file()
    for chain in grid.chains(runs):
        assert [r.config.k for r in chain] == [None, 5, 10, 25, 50, 100]


def test_resuming_refuses_a_complete_run_whose_predictions_changed(
    tmp_path: Path, frozen: tuple[RunConfig, SplitsConfig, Path]
) -> None:
    experiment = grid.load_experiment(_experiment(tmp_path, frozen))
    runs = [r for r in grid.plan_runs(experiment, models=["pca-knn"]) if r.seed == 0][:2]
    assert grid.run_grid(runs, experiment.results_dir) == (2, 0)
    run_dir = experiment.results_dir / runner.make_run_id(runs[0].config, 0)
    assert runner.check_resumable(run_dir)
    assert not runner.check_resumable(experiment.results_dir / "never-made")

    path = run_dir / runner.PREDICTIONS_FILE
    path.write_bytes(path.read_bytes() + b"\0")

    with pytest.raises(ValueError, match="does not match the hash"):
        runner.check_resumable(run_dir)
    with pytest.raises(RuntimeError, match=r"the grid stops here: .* does not match the hash"):
        grid.run_grid(runs, experiment.results_dir)
    with pytest.raises(ValueError, match="Nothing was deleted or rerun"):
        runner.run(runs[0].config, 0, experiment.results_dir)
    # Nothing was deleted, and the other run is still skipped on its own.
    assert path.is_file()
    assert grid.run_grid(runs[1:], experiment.results_dir) == (0, 1)


def test_the_stage_9d_configs_plan_blocks_b_to_e(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)

    def plan(name: str) -> list[grid.PlannedRun]:
        return grid.plan_runs(grid.load_experiment(Path(f"configs/experiment_stage9_{name}.yaml")))

    new = {"d1-donor-f1", "d1-donor-f2", "d1-donor-f3", "d1-donor-f4", "d4-pbmc"}
    blocks = {
        "B": plan("existing_knn") + plan("existing_probe"),
        "C": plan("newmodels_knn") + plan("newmodels_probe"),
        "D": plan("newmodels_v1_knn") + plan("newmodels_v1_probe"),
        "E": plan("scgpt_finetune"),
    }
    assert {b: len(r) for b, r in blocks.items()} == {"B": 600, "C": 600, "D": 420, "E": 25}
    ids = [runner.make_run_id(r.config, r.seed) for runs in blocks.values() for r in runs]
    assert len(set(ids)) == 1645
    assert {r.config.dataset.name for r in blocks["B"]} == new
    assert {r.config.dataset.name for r in blocks["E"]} == new
    assert {r.config.dataset.name for r in blocks["D"]} == {"d1-pancreas", "d2-immune", "d3-ms"}
    assert {r.config.model.name for r in blocks["B"]} == {
        "scgpt-knn", "scgpt-probe", "geneformer-knn", "geneformer-probe"
    }  # fmt: skip
    # Block E: full data only, scgpt-ft as in v1.0.
    assert {(r.config.model.name, r.config.k, r.config.split) for r in blocks["E"]} == {
        ("scgpt-ft", None, "ood")
    }
    # The models of blocks B and E are the v1.0 ones, unchanged; block D's are block C's.
    v1 = [
        r
        for name in ("scgpt_knn", "scgpt_probe", "geneformer_knn", "geneformer_probe")
        for r in grid.plan_runs(grid.load_experiment(Path(f"configs/experiment_{name}.yaml")))
    ]
    v1 += grid.plan_runs(grid.load_experiment(Path("configs/experiment_scgpt_finetune.yaml")))
    old = {r.config.model.name: r.config.model for r in v1}
    for r in blocks["B"] + blocks["E"]:
        assert r.config.model == old[r.config.model.name]
    assert {r.config.model.name: r.config.model for r in blocks["D"]} == {
        r.config.model.name: r.config.model for r in blocks["C"]
    }
    # Block D repeats the v1.0 grid shape: per model 3 datasets x (OOD, IID, 5 few-shot) x 5.
    assert sum(r.config.split == "iid" for r in blocks["D"]) == 4 * 3 * 5
