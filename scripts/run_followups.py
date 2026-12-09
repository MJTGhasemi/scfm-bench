"""Run the Stage 7 follow-up runs listed in plan.json (`analysis/followups.py prepare`).

Usage: python scripts/run_followups.py PLAN --env main|scgpt|geneformer [--jobs n]
                                            [--analysis b|c|d]

Each entry is one `scfm_bench.runner` call, run with this interpreter (start the script
with the environment named by --env). Complete runs are skipped by the runner. Few-shot
entries wait for their full-data run (they are started after all full-data entries).
Nothing new starts once `results/STOP_SPEND` (the spend guard's file) exists.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STOP_FILE = Path("/workspace/scfm-bench/results/STOP_SPEND")


def command(entry: dict[str, object], jobs: int) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "scfm_bench.runner",
        "--dataset",
        str(entry["dataset"]),
        "--model",
        str(entry["model"]),
        "--regime",
        str(entry["regime"]),
        "--split",
        str(entry["split"]),
        "--seed",
        str(entry["seed"]),
        "--results-dir",
        str(entry["results_dir"]),
        "--concurrent-jobs",
        str(jobs),
    ]
    if entry.get("k") is not None:
        cmd += ["--k", str(entry["k"])]
    return cmd


def run_one(entry: dict[str, object], jobs: int) -> tuple[str, int]:
    if STOP_FILE.exists():
        return str(entry["name"]), -1
    done = subprocess.run(command(entry, jobs), capture_output=True, text=True, check=False)
    if done.returncode != 0:
        sys.stderr.write(f"FAILED {entry['name']}:\n{done.stderr[-3000:]}\n")
    return str(entry["name"]), done.returncode


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--env", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--analysis")
    args = parser.parse_args(argv)
    entries = [e for e in json.loads(args.plan.read_text()) if e["env"] == args.env]
    if args.analysis:
        entries = [e for e in entries if e["analysis"] == args.analysis]
    failed = 0
    for phase in (
        [e for e in entries if e.get("k") is None],
        [e for e in entries if e.get("k") is not None],
    ):
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for name, code in pool.map(lambda e: run_one(e, args.jobs), phase):
                print(
                    f"{'ok' if code == 0 else 'stopped' if code == -1 else 'FAILED'} {name}",
                    flush=True,
                )
                failed += code != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
