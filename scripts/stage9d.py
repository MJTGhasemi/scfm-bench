"""Sub-stage 9d on the pod: the check before every launch, and the progress report.

Usage (from the repo root):
  uv run python scripts/stage9d.py gate      # exit 1 if nothing more may be launched
  uv run python scripts/stage9d.py gate-e    # the same, plus MJ's rule for block E
  uv run python scripts/stage9d.py status    # progress (`make stage9d-status`)

`gate` passes when tracked files have no uncommitted change, the billed spend is under the
launch stop of configs/spend_stage9.yaml (and no stop file exists), and the volume keeps
the free space of configs/stage9d.yaml. `status` reads run records, seals and logs only:
no prediction and no label.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import spend_guard

from scfm_bench import grid
from scfm_bench.config import read_yaml_mapping
from scfm_bench.provenance import git_state
from scfm_bench.runner import is_complete, make_run_id

CONFIG = Path("configs/stage9d.yaml")
SPEND = Path("configs/spend_stage9.yaml")
SEAL_DIR = Path("results/cache/sealed")
LOG = Path("results/logs/stage9d.log")
SEEDS = range(5)


def volume_free_mib(cfg: dict[str, object]) -> int:
    """Free space on the volume: its measured quota minus what `du` finds."""
    out = subprocess.run(
        ["du", "-s", "--block-size=1M", str(cfg["volume"])],
        capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    return int(str(cfg["volume_quota_mib"])) - int(out.split()[0])


def seal_names(cfg: dict[str, object]) -> list[str]:
    names: list[str] = []
    seals: dict[str, list[str]] = cfg["seals"]  # type: ignore[assignment]
    for family, datasets in seals.items():
        for dataset in datasets:
            if family == "scgpt":
                names += [f"{family}__{dataset}__seed{s}" for s in SEEDS]
            else:
                names.append(f"{family}__{dataset}")
    return names


def gate(block_e: bool) -> int:
    cfg = read_yaml_mapping(CONFIG)
    stops = read_yaml_mapping(SPEND)
    usd, hours, _ = spend_guard.spend()
    free = volume_free_mib(cfg)
    problems = []
    if git_state()[1] is not False:
        problems.append("tracked files have uncommitted changes")
    if usd >= float(stops["launch_stop_usd"]) or spend_guard.STOP_FILE.exists():
        problems.append(f"spend ${usd:.2f} is at the launch stop or a stop file exists")
    if free < int(cfg["min_free_mib"]):
        problems.append(f"{free} MiB free on the volume, under {cfg['min_free_mib']}")
    if block_e:
        price = float(read_yaml_mapping(spend_guard.COMPUTE)["gpu_hourly_usd"])
        total = usd + float(cfg["block_e_forecast_hours"]) * price
        print(f"block E: spend ${usd:.2f} plus forecast = ${total:.2f}")
        if total >= float(cfg["block_e_limit_usd"]):
            problems.append(f"block E would bring the spend to ${total:.2f}")
    state = "STOP: " + "; ".join(problems) if problems else "ok"
    print(f"gate {state} (uptime {hours:.2f} h, billed ${usd:.2f}, {free} MiB free)")
    return 1 if problems else 0


def status() -> int:
    cfg = read_yaml_mapping(CONFIG)
    stops = read_yaml_mapping(SPEND)
    now = dt.datetime.now(dt.UTC)
    usd, hours, _ = spend_guard.spend()
    print(f"{now:%Y-%m-%d %H:%M} UTC = {now.astimezone(ZoneInfo('America/Toronto')):%H:%M %Z}")
    print(
        f"spend ${usd:.2f} (uptime {hours:.2f} h); launch stop ${stops['launch_stop_usd']}, "
        f"hard stop ${stops['hard_stop_usd']}; {volume_free_mib(cfg)} MiB free on the volume"
    )
    alive = subprocess.run(["pgrep", "-f", "stage9d_pipeline.sh"], capture_output=True)
    print("pipeline: " + ("running" if alive.returncode == 0 else "NOT running"))
    names = seal_names(cfg)
    sealed = [n for n in names if (SEAL_DIR / f"{n}.json").is_file()]
    print(f"embedding caches sealed: {len(sealed)} of {len(names)}")
    done_all = total_all = 0
    blocks: dict[str, list[str]] = cfg["grids"]  # type: ignore[assignment]
    for block, files in blocks.items():
        done = total = 0
        for name in files:
            experiment = grid.load_experiment(Path(f"configs/{name}.yaml"))
            for planned in grid.plan_runs(experiment):
                run_id = make_run_id(planned.config, planned.seed)
                total += 1
                done += is_complete(experiment.results_dir / run_id)
        print(f"block {block}: {done} of {total} runs complete")
        done_all, total_all = done_all + done, total_all + total
    print(f"all blocks: {done_all} of {total_all} runs complete")
    if LOG.is_file():
        print("last lines of " + str(LOG) + ":")
        for line in LOG.read_text().splitlines()[-6:]:
            print("  " + line[:200])
    return 0


def main(argv: list[str]) -> int:
    mode = argv[0] if argv else "status"
    if mode == "status":
        return status()
    if mode in ("gate", "gate-e"):
        return gate(block_e=mode == "gate-e")
    raise SystemExit(f"unknown mode {mode!r}; use gate, gate-e or status")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
