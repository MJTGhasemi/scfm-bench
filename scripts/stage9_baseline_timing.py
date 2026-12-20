"""Stage 9b: time the baselines before the grid is launched, then forecast the 755 runs.

Usage (from the repo root):
  uv run python scripts/stage9_baseline_timing.py run        # the timing runs
  uv run python scripts/stage9_baseline_timing.py forecast   # the forecast, as markdown

`run`: for one D1-donor fold and for D4, every baseline B0 to B5 at full training data,
seed 0, and B1 to B5 at k=100 (the largest few-shot budget), one run at a time, into
`results/timing_stage9/runs` (never `results/runs`). scVI's cache points at an empty
directory under `results/timing_stage9/`, so the full-data run pays for its scVI model
and the k=100 run reads it from the cache, as in the grid. Each run's launcher wall-clock
(interpreter start and data load included) and exit status go to `log.jsonl`; a run
already logged with exit 0 is not repeated. These runs are never scored.

`forecast`, for the grid run one at a time:
- a full-data run on the timed split takes its measured time; on another D1-donor fold,
  the timed fold's time scaled by the number of training cells (assumed linear);
- a few-shot run at any k takes the measured k=100 time of its dataset (assumed an upper
  bound for k < 100; for a fold, the timed fold's time unscaled);
- every seed is assumed to cost what seed 0 cost.
MJ's rule: if the forecast is over 12 hours, stop and ask before launching.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

OUT = Path("results/timing_stage9")
LOG = OUT / "log.jsonl"
SPLITS_ROOT = Path("data/splits")
# Split name -> its directory under data/splits.
SPLIT_DIRS = {
    "d1-donor-f1": "d1-donor/f1",
    "d1-donor-f2": "d1-donor/f2",
    "d1-donor-f3": "d1-donor/f3",
    "d1-donor-f4": "d1-donor/f4",
    "d4-pbmc": "d4-pbmc",
}
# The timed split of each family, and the splits whose runs it forecasts.
TIMED = {
    "d1-donor-f1": ("d1-donor-f1", "d1-donor-f2", "d1-donor-f3", "d1-donor-f4"),
    "d4-pbmc": ("d4-pbmc",),
}
MAJORITY = "majority"
# (name, model config, config key of its cache or None)
MODELS = (
    (MAJORITY, "configs/models/majority.yaml", None),
    ("lr", "configs/models/lr.yaml", None),
    ("pca-knn", "configs/models/pca_knn.yaml", None),
    ("mlp", "configs/models/mlp.yaml", None),
    ("lightgbm", "configs/models/lightgbm.yaml", None),
    ("scvi-lr", "configs/models/scvi_lr.yaml", "cache_dir"),
)
TIMED_K = 100
SEEDS = 5
FEWSHOT_BUDGETS = 5
LIMIT_H = 12.0
MARGIN = 1.5


def _model_config(path: str, cache_key: str | None) -> str:
    """The model config itself, or a copy whose cache is the timing cache."""
    if cache_key is None:
        return path
    data = yaml.safe_load(Path(path).read_text())
    data["params"][cache_key] = str(OUT / "cache" / data["name"])
    target = OUT / "configs" / Path(path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(target)


def _log_entries() -> list[dict[str, object]]:
    if not LOG.is_file():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def run_timing() -> int:
    """Make the timing runs that are not logged yet. Returns the exit status."""
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(e["split"], e["model"], e["k"]) for e in _log_entries() if e["exit"] == 0}
    for split in TIMED:
        for name, path, cache_key in MODELS:
            for k in (None,) if name == MAJORITY else (None, TIMED_K):
                label = "full" if k is None else str(k)
                if (split, name, label) in done:
                    continue
                cmd = [sys.executable, "-m", "scfm_bench.runner"]
                cmd += ["--dataset", f"configs/runs/{split}.dataset.yaml"]
                cmd += ["--model", _model_config(path, cache_key)]
                cmd += ["--regime", "scratch", "--split", "ood", "--seed", "0"]
                cmd += ["--results-dir", str(OUT / "runs"), "--concurrent-jobs", "1"]
                if k is not None:
                    cmd += ["--k", str(k)]
                started = dt.datetime.now(dt.UTC)
                start = time.perf_counter()
                finished = subprocess.run(cmd, capture_output=True, text=True, check=False)
                entry = {
                    "split": split,
                    "model": name,
                    "k": label,
                    "started": started.isoformat(timespec="seconds"),
                    "launcher_s": time.perf_counter() - start,
                    "exit": finished.returncode,
                }
                with LOG.open("a") as handle:
                    handle.write(json.dumps(entry) + "\n")
                sys.stdout.write(json.dumps(entry) + "\n")
                sys.stdout.flush()
                if finished.returncode != 0:
                    sys.stderr.write(finished.stderr[-3000:])
                    return 1
    return 0


def _n_train(split: str) -> int:
    meta = json.loads((SPLITS_ROOT / SPLIT_DIRS[split] / "splits.json").read_text())
    return int(meta["ood"]["n_train"])


def forecast() -> int:
    """Print the measured times and the forecast. Returns 1 if a timing run is missing."""
    measured = {
        (str(e["split"]), str(e["model"]), str(e["k"])): float(str(e["launcher_s"]))
        for e in _log_entries()
        if e["exit"] == 0
    }
    lines = [
        "| split | model | training cells | full data, s | k=100, s |",
        "|---|---|---:|---:|---:|",
    ]
    per_model: dict[str, float] = {}
    n_runs = 0
    for timed, targets in TIMED.items():
        for name, _, _ in MODELS:
            try:
                full = measured[(timed, name, "full")]
                few = 0.0 if name == MAJORITY else measured[(timed, name, str(TIMED_K))]
            except KeyError as exc:
                sys.stderr.write(f"no timing run for {exc.args[0]}; run the `run` command first\n")
                return 1
            few_text = "-" if name == MAJORITY else f"{few:.1f}"
            lines.append(f"| {timed} | {name} | {_n_train(timed)} | {full:.1f} | {few_text} |")
            for target in targets:
                scaled = full * _n_train(target) / _n_train(timed)
                if name == MAJORITY:
                    seconds, runs = scaled, 1
                else:
                    seconds = SEEDS * (scaled + FEWSHOT_BUDGETS * few)
                    runs = SEEDS * (1 + FEWSHOT_BUDGETS)
                per_model[name] = per_model.get(name, 0.0) + seconds
                n_runs += runs
    total_h = sum(per_model.values()) / 3600
    out = ["Measured, seed 0, one run at a time (launcher wall-clock):", "", *lines, ""]
    out += [f"Forecast for the {n_runs} runs, one at a time:", ""]
    out += ["| model | hours |", "|---|---:|"]
    out += [f"| {name} | {seconds / 3600:.2f} |" for name, seconds in per_model.items()]
    out += [f"| **total** | **{total_h:.2f}** |", ""]
    out.append(
        f"Point forecast {total_h:.2f} h; with the {MARGIN} margin {total_h * MARGIN:.2f} h. "
        f"Limit {LIMIT_H:.0f} h: the point forecast is "
        f"{'OVER the limit: stop and ask' if total_h > LIMIT_H else 'under the limit'}."
    )
    sys.stdout.write("\n".join(out) + "\n")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "forecast"])
    args = parser.parse_args(argv)
    return run_timing() if args.command == "run" else forecast()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
