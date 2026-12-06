"""Table of the throughput test: runs per hour and peak GPU memory at each level.

Usage: uv run python scripts/throughput_report.py
Reads results/throughput/levels.jsonl (wall-clock and exit status per level, written by
scripts/throughput_test.sh) and the run records under results/throughput/jobs<n>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scfm_bench.report import tables

ROOT = Path("results/throughput")


def main() -> None:
    rows = []
    for line in (ROOT / "levels.jsonl").read_text().splitlines():
        level = json.loads(line)
        records = [
            json.loads(p.read_text())
            for p in sorted((ROOT / f"jobs{level['jobs']}").glob("*/run.json"))
        ]
        complete = [r for r in records if r.get("status") == "complete"]
        hours = (level["end"] - level["start"]) / 3600
        gpu = [r["gpu"] for r in complete]
        rows.append(
            {
                "jobs": level["jobs"],
                "runs_complete": len(complete),
                "exit_code": level["exit_code"],
                "out_of_memory_lines": level["oom_lines"],
                "wall_clock_h": hours,
                "runs_per_hour": len(complete) / hours,
                "peak_allocated_gb_max": max(g["peak_memory_allocated_gb"] for g in gpu),
                "peak_reserved_gb_max": max(g["peak_memory_reserved_gb"] for g in gpu),
                "sum_of_run_hours": sum(g["gpu_hours"] for g in gpu),
            }
        )
    print(tables.to_markdown(pd.DataFrame(rows).round(3)))


if __name__ == "__main__":
    main()
