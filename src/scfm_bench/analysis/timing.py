"""Collect the Stage 7 timing pass into `results/timing/timings.parquet` (records only).

Usage: python -m scfm_bench.analysis.timing [--timing results/timing]

One row per timing run: the runner's `total_s` (data load, fit, predict) as wall-clock
hours, dollars at the pod's hourly price (every model: the whole pod is rented), GPU-hours
and peak GPU memory for the FM runs, the launcher's wall-clock (interpreter start
included), and the hardware. No prediction or label is read.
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect the timing pass.")
    parser.add_argument("--timing", type=Path, default=Path("results/timing"))
    parser.add_argument("--compute", type=Path, default=Path("configs/compute.yaml"))
    args = parser.parse_args(argv)
    hourly = float(read_yaml_mapping(args.compute)["gpu_hourly_usd"])
    frame = collect(args.timing, hourly)
    frame.to_parquet(args.timing / "timings.parquet", index=False)
    print(f"wrote {args.timing / 'timings.parquet'}: {len(frame)} runs")


if __name__ == "__main__":
    main()
