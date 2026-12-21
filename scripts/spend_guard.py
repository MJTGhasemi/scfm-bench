"""Billed spend on this pod, and the guard that enforces MJ's stop (Stage 5, after the gate).

Usage:
  uv run python scripts/spend_guard.py status [config]  # print spend; exit 1 at the launch stop
  uv run python scripts/spend_guard.py watch [config]   # check every minute (run in tmux)

`config` defaults to configs/forecast_post_pilot.yaml (Stage 5); Stage 6 passes
configs/forecast_geneformer.yaml.

Spend is the pod's uptime times the hourly price: the pod is billed for every second it
is up, and that already contains every run made on it, so run-record costs are printed
as a cross-check and not added (adding them would count run time twice). The pod's start
is the start time of the container's first process. Thresholds are in the config:
- at `launch_stop_usd` the grid launchers are terminated (SIGTERM to `scfm_bench.grid`
  processes only); runs already started finish and are complete, nothing new starts
  (the Stage 9d pipeline checks the same stop before each of its launches);
  `results/STOP_SPEND` is written so no further grid is launched by hand;
- at `hard_stop_usd` every run process is terminated too, and so are the Stage 9d
  pipeline and its embedding steps. An interrupted run leaves
  only its temporary directory (runs are written to a temp path and renamed), so it is
  never counted as complete.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from scfm_bench.config import read_yaml_mapping

CONFIG = Path("configs/forecast_post_pilot.yaml")
COMPUTE = Path("configs/compute.yaml")
STOP_FILE = Path("results/STOP_SPEND")
RECORD_DIRS = (Path("results/runs"), Path("results/rerun_check"), Path("results/throughput"))
POLL_S = 60

logger = logging.getLogger("spend_guard")


def pod_start() -> dt.datetime:
    """Start of the container's first process, in UTC."""
    out = subprocess.run(
        ["ps", "-o", "lstart=", "-p", "1"],
        capture_output=True,
        text=True,
        check=True,
        env={"LC_ALL": "C", "TZ": "UTC"},
    ).stdout.strip()
    return dt.datetime.strptime(out, "%a %b %d %H:%M:%S %Y").replace(tzinfo=dt.UTC)


def run_record_cost(since: dt.datetime) -> float:
    """GPU cost in the run records of runs started on this pod."""
    total = 0.0
    for directory in RECORD_DIRS:
        for path in directory.glob("**/run.json"):
            record = json.loads(path.read_text())
            started = dt.datetime.fromisoformat(record.get("started_at_utc", "1970-01-01"))
            if started.tzinfo is None:
                started = started.replace(tzinfo=dt.UTC)
            if started >= since and record.get("gpu"):
                total += float(record["gpu"]["cost_usd"])
    return total


def spend() -> tuple[float, float, dt.datetime]:
    """(billed spend in USD, uptime in hours, pod start)."""
    start = pod_start()
    hours = (dt.datetime.now(dt.UTC) - start).total_seconds() / 3600
    return hours * float(read_yaml_mapping(COMPUTE)["gpu_hourly_usd"]), hours, start


def _terminate(pattern: str) -> None:
    subprocess.run(["pkill", "-TERM", "-f", pattern], check=False)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = read_yaml_mapping(Path(argv[1]) if len(argv) > 1 else CONFIG)
    launch_stop, hard_stop = float(cfg["launch_stop_usd"]), float(cfg["hard_stop_usd"])
    mode = argv[0] if argv else "status"
    if mode == "status":
        usd, hours, start = spend()
        print(
            f"pod start {start:%Y-%m-%d %H:%M:%S} UTC; uptime {hours:.2f} h; billed ${usd:.2f}; "
            f"run records on this pod ${run_record_cost(start):.2f}; "
            f"launch stop ${launch_stop:.2f}; hard stop ${hard_stop:.2f}"
        )
        return 1 if usd >= launch_stop or STOP_FILE.exists() else 0
    if mode != "watch":
        raise SystemExit(f"unknown mode {mode!r}; use status or watch")
    while True:
        usd, hours, _ = spend()
        if usd >= hard_stop:
            logger.error("billed $%.2f >= hard stop $%.2f: terminating every run", usd, hard_stop)
            STOP_FILE.write_text(f"hard stop at ${usd:.2f}\n")
            _terminate("stage9d_pipeline.sh")
            _terminate("scfm_bench.grid")
            _terminate("scfm_bench.runner")
            _terminate("scfm_bench.models.")  # the embedding steps of Stage 9d
        elif usd >= launch_stop:
            if not STOP_FILE.exists():
                logger.error("billed $%.2f >= launch stop $%.2f: no new runs", usd, launch_stop)
                STOP_FILE.write_text(f"launch stop at ${usd:.2f}\n")
            _terminate("scfm_bench.grid")
        else:
            logger.info("uptime %.2f h, billed $%.2f", hours, usd)
        time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
