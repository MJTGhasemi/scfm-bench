"""Run the baseline grid of `configs/experiment.yaml`, one runner process per run.

Usage: python -m scfm_bench.grid --config configs/experiment.yaml [--dataset d1-pancreas]

Each run is a separate `python -m scfm_bench.runner` process: a run is one CLI call, its
timing is not affected by the previous run, and LightGBM and PyTorch never share a process
(docs/DECISIONS.md, Stage 4). The grid is resumable: a complete run whose saved predictions
match the hash in its record is skipped, and a complete run that fails that check stops
the grid without deleting anything. Per model and seed the full-data runs come first,
because a few-shot run takes its hyperparameters from them.

With `--jobs N`, up to N runs execute at once. The few-shot runs of a model and seed still
wait for their full-data run. Timings of such runs are contended and are recorded as such.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field, ValidationError

from scfm_bench.config import (
    ConfigError,
    Regime,
    RunConfig,
    SplitName,
    Strict,
    compose_run_config,
    read_yaml_mapping,
)
from scfm_bench.provenance import git_state
from scfm_bench.runner import check_resumable, is_complete, make_run_id

logger = logging.getLogger(__name__)


class FewShotGrid(Strict):
    split: SplitName
    ks: list[int] = Field(min_length=1)


class ExperimentConfig(Strict):
    """Paths are relative to the working directory, which is the repo root."""

    results_dir: Path
    regime: Regime
    datasets: list[Path] = Field(min_length=1)
    models: list[Path] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    splits: list[SplitName] = Field(min_length=1)
    # None: full data only (Stage 9 block E).
    fewshot: FewShotGrid | None = None


@dataclass(frozen=True)
class PlannedRun:
    dataset_path: Path
    model_path: Path
    config: RunConfig
    seed: int

    def command(self, results_dir: Path, jobs: int = 1) -> list[str]:
        command = [sys.executable, "-m", "scfm_bench.runner"]
        command += ["--dataset", str(self.dataset_path), "--model", str(self.model_path)]
        command += ["--regime", self.config.regime, "--split", self.config.split]
        if self.config.k is not None:
            command += ["--k", str(self.config.k)]
        command += ["--seed", str(self.seed), "--results-dir", str(results_dir)]
        return [*command, "--concurrent-jobs", str(jobs)]


def load_experiment(path: Path) -> ExperimentConfig:
    """Load and validate the experiment grid.

    Raises:
        ConfigError: if the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        return ExperimentConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc


def plan_runs(
    experiment: ExperimentConfig,
    datasets: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
) -> list[PlannedRun]:
    """Every run of the grid, optionally restricted to named datasets and models.

    Raises:
        ConfigError: if a requested dataset or model name is not in the grid.
    """
    runs: list[PlannedRun] = []
    seen_datasets, seen_models = set(), set()
    for dataset_path in experiment.datasets:
        for model_path in experiment.models:

            def cell(
                split: str, k: int | None, d: Path = dataset_path, m: Path = model_path
            ) -> RunConfig:
                return compose_run_config(d, m, split=split, regime=experiment.regime, k=k)

            first = cell(experiment.splits[0], None)
            seen_datasets.add(first.dataset.name)
            seen_models.add(first.model.name)
            if datasets is not None and first.dataset.name not in datasets:
                continue
            if models is not None and first.model.name not in models:
                continue
            configs = [cell(split, None) for split in experiment.splits]
            if experiment.fewshot is not None:
                configs += [cell(experiment.fewshot.split, k) for k in experiment.fewshot.ks]
            for seed in experiment.seeds:
                runs += [PlannedRun(dataset_path, model_path, c, seed) for c in configs]
    for wanted, seen, kind in (
        (datasets, seen_datasets, "dataset"),
        (models, seen_models, "model"),
    ):
        unknown = sorted(set(wanted or ()) - seen)
        if unknown:
            raise ConfigError(f"unknown {kind} {unknown}; the grid has {sorted(seen)}")
    return runs


def chains(runs: Sequence[PlannedRun]) -> list[list[PlannedRun]]:
    """Group runs into chains that must execute in order; chains are independent.

    A few-shot run follows the full-data run of the same dataset, model, split and seed.
    Every other run is a chain of its own. Chains keep the order of `runs`.
    """
    grouped: dict[tuple[str, str, str, int], list[PlannedRun]] = {}
    for planned in runs:
        config = planned.config
        key = (config.dataset.name, config.model.name, config.split, planned.seed)
        grouped.setdefault(key, []).append(planned)
    return [sorted(chain, key=lambda r: r.config.k is not None) for chain in grouped.values()]


def _run_chain(chain: Sequence[PlannedRun], results_dir: Path, jobs: int) -> tuple[int, int]:
    executed = skipped = 0
    for planned in chain:
        run_id = make_run_id(planned.config, planned.seed)
        try:
            done_before = check_resumable(results_dir / run_id)
        except ValueError as exc:
            raise RuntimeError(f"the grid stops here: {exc}") from exc
        if done_before:
            skipped += 1
            continue
        start = time.perf_counter()
        done = subprocess.run(planned.command(results_dir, jobs), capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(
                f"run {run_id} failed with exit code {done.returncode}; the grid stops here.\n"
                f"{done.stderr[-4000:]}"
            )
        executed += 1
        logger.info("done %s in %.1fs", run_id, time.perf_counter() - start)
    return executed, skipped


def run_grid(runs: Sequence[PlannedRun], results_dir: Path, jobs: int = 1) -> tuple[int, int]:
    """Execute the planned runs, skipping complete ones, up to `jobs` at a time.

    With one job the runs execute in the order given. With more, independent chains (see
    `chains`) execute concurrently.

    Returns:
        (runs executed, runs skipped).

    Raises:
        ValueError: if `jobs` is below 1.
        RuntimeError: on the first run whose process fails. With one job nothing after it
            is started; with more, chains not yet started are cancelled and the running
            ones finish. Also when a complete run fails its hash check.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, found {jobs}")
    ordered = [list(runs)] if jobs == 1 else chains(runs)
    executed = skipped = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_run_chain, chain, results_dir, jobs) for chain in ordered]
        try:
            for future in futures:
                done, passed = future.result()
                executed, skipped = executed + done, skipped + passed
        except RuntimeError:
            for future in futures:
                future.cancel()
            raise
    return executed, skipped


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the baseline grid, one process per run.")
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML")
    parser.add_argument("--dataset", action="append", help="restrict to this dataset (repeatable)")
    parser.add_argument("--model", action="append", help="restrict to this model (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    parser.add_argument(
        "--jobs", type=int, default=1, help="runs to execute at once (timings become contended)"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="run from uncommitted code (not scoreable)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    experiment = load_experiment(args.config)
    runs = plan_runs(experiment, args.dataset, args.model)
    if args.dry_run:
        for planned in runs:
            done = is_complete(experiment.results_dir / make_run_id(planned.config, planned.seed))
            sys.stdout.write(
                f"{'done' if done else 'todo'} {make_run_id(planned.config, planned.seed)}\n"
            )
        return
    if not args.allow_dirty and git_state()[1] is not False:
        parser.error(
            "the git tree has uncommitted changes; `make score` refuses such runs. Commit first."
        )
    logger.info("grid start: %d runs planned, %d at a time", len(runs), args.jobs)
    executed, skipped = run_grid(runs, experiment.results_dir, args.jobs)
    logger.info("grid done: %d runs executed, %d already complete", executed, skipped)


if __name__ == "__main__":
    main()
