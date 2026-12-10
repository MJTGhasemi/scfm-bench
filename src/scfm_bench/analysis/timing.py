"""Collect the Stage 7 timing pass into `results/timing/timings.parquet` (records only).

Usage: python -m scfm_bench.analysis.timing [--timing results/timing]

One row per timing run: the runner's `total_s` (data load, fit, predict) as wall-clock
hours, dollars at the pod's hourly price (every model: the whole pod is rented), GPU-hours
and peak GPU memory for the FM runs, the launcher's wall-clock (interpreter start
included), and the hardware. No prediction or label is read.

Two more tables go to `results/analysis/` for the cost notes on B1 (logistic regression),
whose search fits 12 candidates and records one fit time for all of them:
`timing_b1_search.parquet` (per timing run and penalty: candidates, solver, iterations,
candidates at the iteration cap; time per candidate was not recorded) and
`timing_b1_single_fits.parquet` (the follow-up B1 runs of this stage, which fit a single
candidate each, so their fit time belongs to one penalty; they ran several at a time on
other training sets, so they are indirect evidence and not a cost).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.config import read_yaml_mapping
from scfm_bench.eval.summary import discover_runs
from scfm_bench.provenance import RunRecord
from scfm_bench.runner import RUN_RECORD_FILE


def collect(timing: Path, hourly_usd: float) -> pd.DataFrame:
    log = {}
    for line in (timing / "log.jsonl").read_text().splitlines():
        entry = json.loads(line)
        log[(entry["dataset"], entry["model"], entry["k"])] = entry
    cpu_note = (
        f"{os.environ.get('RUNPOD_CPU_COUNT', '?')} vCPUs allotted, "
        f"{os.environ.get('RUNPOD_MEM_GB', '?')} GB RAM"
    )
    rows = []
    for run_dir in discover_runs(timing / "runs"):
        r = RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())
        k = "full" if r.k is None else str(r.k)
        entry = log.get((r.dataset, r.model, k), {})
        gpu = r.gpu
        hours = r.timings.total_s / 3600
        rows.append(
            {
                "dataset": r.dataset,
                "model": r.model,
                "k": k,
                "hours": hours,
                "usd": hours * hourly_usd,
                "gpu_hours": None if gpu is None else gpu.get("gpu_hours"),
                "peak_gpu_gb": None if gpu is None else gpu.get("peak_memory_reserved_gb"),
                "launcher_hours": entry.get("launcher_s", float("nan")) / 3600,
                "started": r.started_at_utc,
                "ended": entry.get("started", r.started_at_utc),
                "gpu_device": "an RTX 4090" if gpu is None else f"an {gpu.get('device')}",
                "cpu_note": cpu_note,
                "git_dirty": r.git_dirty,
                "concurrent_jobs": r.concurrent_jobs,
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        end = pd.to_datetime(frame["started"]) + pd.to_timedelta(frame["launcher_hours"], unit="h")
        frame["ended"] = end.dt.strftime("%Y-%m-%d %H:%M")
        frame["started"] = pd.to_datetime(frame["started"]).dt.strftime("%Y-%m-%d %H:%M")
    return frame


def _penalty(l1_ratio: float) -> str:
    return "L2" if float(l1_ratio) == 0 else "L1"


def b1_search(timing: Path) -> pd.DataFrame:
    """Per timing run of B1 and penalty: what the run record holds about the candidates."""
    rows = []
    for run_dir in discover_runs(timing / "runs"):
        r = RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())
        if r.model != "lr" or not r.selection:
            continue
        selected = _penalty((r.selected_params or {})["l1_ratio"])
        for penalty in ("L2", "L1"):
            cands = [c for c in r.selection if _penalty(c["params"]["l1_ratio"]) == penalty]
            rows.append(
                {
                    "dataset": r.dataset,
                    "k": "full" if r.k is None else str(r.k),
                    "n_train": r.n_train,
                    "penalty": penalty,
                    "solver": ", ".join(sorted({str(c["solver"]) for c in cands})),
                    "candidates": len(cands),
                    "n_iter_min": min(int(c["n_iter"]) for c in cands),
                    "n_iter_max": max(int(c["n_iter"]) for c in cands),
                    "max_iter": max(int(c["max_iter"]) for c in cands),
                    "at_cap": sum(bool(c["hit_iteration_cap"]) for c in cands),
                    "selected": penalty == selected,
                    "run_fit_s": r.timings.fit_s,
                }
            )
    return pd.DataFrame(rows)


def b1_single_fits(followups: Path) -> pd.DataFrame:
    """Follow-up B1 runs (one candidate each), grouped by dataset, arm and penalty."""
    rows = []
    for part in ("b", "d"):
        runs = followups / part / "runs"
        if not runs.is_dir():
            continue
        for run_dir in discover_runs(runs):
            r = RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())
            fit = r.fit_info.get("selected_fit")
            if not r.model.startswith("lr") or r.selection or not fit or not r.selected_params:
                continue
            rows.append(
                {
                    "dataset": r.dataset,
                    "arm": r.model,
                    "n_train": r.n_train,
                    "penalty": _penalty(r.selected_params["l1_ratio"]),
                    "solver": str(fit["solver"]),
                    "n_iter": int(fit["n_iter"]),
                    "fit_s": r.timings.fit_s,
                    "concurrent_jobs": r.concurrent_jobs,
                }
            )
    if not rows:
        return pd.DataFrame()
    grouped = pd.DataFrame(rows).groupby(
        ["dataset", "arm", "n_train", "penalty", "solver"], as_index=False
    )
    return grouped.agg(
        runs=("fit_s", "size"),
        n_iter_min=("n_iter", "min"),
        n_iter_max=("n_iter", "max"),
        fit_s_min=("fit_s", "min"),
        fit_s_max=("fit_s", "max"),
        concurrent_jobs=("concurrent_jobs", "max"),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect the timing pass.")
    parser.add_argument("--timing", type=Path, default=Path("results/timing"))
    parser.add_argument("--compute", type=Path, default=Path("configs/compute.yaml"))
    parser.add_argument("--followups", type=Path, default=Path("results/followups"))
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    hourly = float(read_yaml_mapping(args.compute)["gpu_hourly_usd"])
    frame = collect(args.timing, hourly)
    frame.to_parquet(args.timing / "timings.parquet", index=False)
    print(f"wrote {args.timing / 'timings.parquet'}: {len(frame)} runs")
    search = b1_search(args.timing)
    search.to_parquet(args.analysis / "timing_b1_search.parquet", index=False)
    single = b1_single_fits(args.followups)
    single.to_parquet(args.analysis / "timing_b1_single_fits.parquet", index=False)
    print(f"wrote B1 search ({len(search)} rows) and single fits ({len(single)} rows)")


if __name__ == "__main__":
    main()
