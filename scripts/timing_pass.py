"""Stage 7 timing pass: one OOD run per model and dataset, alone, from empty caches.

Usage (from a clean checkout, after `scripts/forecast_timing.py`):
  python scripts/timing_pass.py --out /workspace/scfm-bench/results/timing \
      --python main=/root/venvs/run-main/bin/python scgpt=... geneformer=... [--with-k25]

For every dataset (D1, D2, D3) and every model (B0 to B5, the scGPT and Geneformer rows),
seed 0, OOD split, full data (and k=25 with --with-k25; MJ's rule dropped those when the
forecast exceeded $10): empties the timing cache directory, then runs `scfm_bench.runner`
with the right environment, one run at a time, into `<out>/runs` (never results/runs).
Models with an embedding or scVI cache run from a copy of their config whose cache points
at the emptied directory, so each run pays for every embedding and scVI model it needs.
Each run's launcher wall-clock (interpreter start included) and exit status go to
`<out>/log.jsonl`. Nothing new starts once the spend guard's stop file exists.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

STOP_FILE = Path("/workspace/scfm-bench/results/STOP_SPEND")
# The pod's CPU quota is 17.85 CPUs (cgroup cpu.cfs_quota_us) while the container sees 128
# host cores, so BLAS and OpenMP would start 128 threads and be throttled. Every timing run
# gets the floor of the quota (docs/DECISIONS.md, Stage 7). LightGBM's n_jobs is in its config.
THREADS = "17"
THREAD_ENV = {
    name: THREADS
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
}
CACHE = Path("/root/timing_cache")
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
# (name, model config, regime, environment, config key of its cache or None)
MODELS = (
    ("majority", "configs/models/majority.yaml", "scratch", "main", None),
    ("lr", "configs/models/lr.yaml", "scratch", "main", None),
    ("pca-knn", "configs/models/pca_knn.yaml", "scratch", "main", None),
    ("mlp", "configs/models/mlp.yaml", "scratch", "main", None),
    ("lightgbm", "configs/models/lightgbm.yaml", "scratch", "main", None),
    ("scvi-lr", "configs/models/scvi_lr.yaml", "scratch", "main", "cache_dir"),
    ("scgpt-knn", "configs/models/scgpt_knn.yaml", "zero_shot_knn", "scgpt", "embedding.cache_dir"),
    (
        "scgpt-probe",
        "configs/models/scgpt_probe.yaml",
        "linear_probe",
        "scgpt",
        "embedding.cache_dir",
    ),
    ("scgpt-ft", "configs/models/scgpt_finetune.yaml", "fine_tune", "scgpt", None),
    ("scgpt-ft-default", "configs/models/scgpt_finetune_default.yaml", "fine_tune", "scgpt", None),
    (
        "geneformer-knn",
        "configs/models/geneformer_knn.yaml",
        "zero_shot_knn",
        "geneformer",
        "embedding.cache_dir",
    ),
    (
        "geneformer-probe",
        "configs/models/geneformer_probe.yaml",
        "linear_probe",
        "geneformer",
        "embedding.cache_dir",
    ),
)


def model_config(path: str, cache_key: str | None, out: Path) -> str:
    """The model config itself, or a copy whose cache points at the timing cache."""
    if cache_key is None:
        return path
    data = yaml.safe_load(Path(path).read_text())
    node = data["params"]
    *parents, leaf = cache_key.split(".")
    for key in parents:
        node = node[key]
    node[leaf] = str(CACHE / data["name"])
    target = out / "configs" / Path(path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(target)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", nargs="+", required=True, help="env=interpreter")
    parser.add_argument("--with-k25", action="store_true")
    args = parser.parse_args(argv)
    pythons = dict(item.split("=", 1) for item in args.python)
    log = args.out / "log.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for name, path, regime, env, cache_key in MODELS:
            ks: list[int | None] = [None]
            if args.with_k25 and name != "majority":
                ks.append(25)
            for k in ks:
                if STOP_FILE.exists():
                    print(f"stop file present: not starting {dataset} {name} k={k}", flush=True)
                    return 2
                shutil.rmtree(CACHE, ignore_errors=True)
                CACHE.mkdir(parents=True)
                cmd = [
                    pythons[env],
                    "-m",
                    "scfm_bench.runner",
                    "--dataset",
                    f"configs/runs/{dataset}.dataset.yaml",
                    "--model",
                    model_config(path, cache_key, args.out),
                    "--regime",
                    regime,
                    "--split",
                    "ood",
                    "--seed",
                    "0",
                    "--results-dir",
                    str(args.out / "runs"),
                    "--concurrent-jobs",
                    "1",
                ]
                if k is not None:
                    cmd += ["--k", str(k)]
                started = dt.datetime.now(dt.UTC)
                start = time.perf_counter()
                done = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    env={**os.environ, **THREAD_ENV},
                )
                entry = {
                    "dataset": dataset,
                    "model": name,
                    "k": "full" if k is None else str(k),
                    "started": started.isoformat(timespec="seconds"),
                    "launcher_s": time.perf_counter() - start,
                    "exit": done.returncode,
                }
                with log.open("a") as handle:
                    handle.write(json.dumps(entry) + "\n")
                print(json.dumps(entry), flush=True)
                if done.returncode != 0:
                    sys.stderr.write(done.stderr[-3000:])
                    return 1
    shutil.rmtree(CACHE, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
