"""Collect the cost of the UCE and TranscriptFormer embeddings from the pod's records.

Usage: python -m scfm_bench.analysis.embedding_cost [--out results/analysis_stage9]

Head runs of these models only read the embedding cache, so their run records hold no
GPU time for the embeddings. It is in three places, all copied from the pod:

  - `steps.jsonl` in each cache directory: cells embedded and the embedding step's own
    clock (the embedding loop and its cache writes; `models/frozen/driver.py`);
  - the seal file of each cache: cells stored, dimension, when the cache was sealed;
  - `results/logs/stage9d.log`: start and end of every pipeline step.

One row per model and dataset goes to `embedding_cost.parquet`. The wall-clock of a cache
is that of the pipeline step during which it was sealed (process start, model loading and
sealing included), and dollars are that wall-clock at the pod's hourly price: the whole pod
is rented while the step runs. `shared_pod` says whether a head grid ran during the step.
Nothing is estimated: a missing or incomplete record raises.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_bench.config import read_yaml_mapping
from scfm_bench.models.frozen.driver import STEPS_FILE

TABLE = "embedding_cost"
# Seal family -> model name of the report.
FAMILIES = {"uce": "UCE", "transcriptformer": "TranscriptFormer"}
_STEP = re.compile(r"^(\S+)Z \[(\w+)\] (start|done) (\S+)(?: in (\d+) s)?$")


def pipeline_steps(log: Path) -> pd.DataFrame:
    """Every finished step of the pipeline log: stream, name, start, end, seconds.

    Raises:
        ValueError: if the log is missing.
    """
    if not log.is_file():
        raise ValueError(f"no pipeline log at {log}; the step times cannot be reported")
    started: dict[tuple[str, str], datetime] = {}
    steps = []
    for line in log.read_text().splitlines():
        match = _STEP.match(line)
        if not match:
            continue
        stamp, stream, event, name, seconds = match.groups()
        when = datetime.fromisoformat(stamp + "+00:00")
        if event == "start":
            started[(stream, name)] = when
        elif (stream, name) in started:
            steps.append(
                {
                    "stream": stream,
                    "name": name,
                    "start": started.pop((stream, name)),
                    "end": when,
                    "seconds": float(seconds),
                }
            )
    return pd.DataFrame(steps, columns=["stream", "name", "start", "end", "seconds"])


def _embedded(cache_dir: Path) -> tuple[int, float]:
    path = cache_dir / STEPS_FILE
    if not path.is_file():
        raise ValueError(f"no {STEPS_FILE} in {cache_dir}; the embedding time is not recorded")
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sum(int(s["cells_embedded"]) for s in lines), sum(float(s["seconds"]) for s in lines)


def collect(root: Path, seal_dir: Path, log: Path, hourly_usd: float) -> pd.DataFrame:
    """One row per sealed UCE or TranscriptFormer cache. `root` holds the `results/cache/...`
    paths that the seal files name (the repository root).

    Raises:
        ValueError: if a record is missing, the steps of a cache do not add up to the cells
            it stores, or no single pipeline step contains its seal time.
    """
    steps = pipeline_steps(log)
    rows: list[dict[str, Any]] = []
    for family, model in FAMILIES.items():
        seals = sorted(seal_dir.glob(f"{family}__*.json"))
        if not seals:
            raise ValueError(f"no seal file of {family} under {seal_dir}")
        for path in seals:
            seal = json.loads(path.read_text())
            dataset = str(seal["name"]).split("__")[1]
            cells, seconds = _embedded(root / seal["cache_dir"])
            if cells != seal["cells_stored"]:
                raise ValueError(
                    f"{seal['name']}: steps embedded {cells} cells, the cache stores "
                    f"{seal['cells_stored']}; the time of the rest is not recorded"
                )
            sealed = datetime.fromisoformat(seal["sealed_at_utc"])
            mine = steps[
                (steps["name"] == f"embed_{family}_{dataset}")
                & (steps["start"] <= sealed)
                & (steps["end"] >= sealed)
            ]
            if len(mine) != 1:
                raise ValueError(f"{seal['name']}: {len(mine)} pipeline steps hold its seal time")
            step = mine.iloc[0]
            heads = steps[
                (steps["stream"] == "heads")
                & steps["name"].str.startswith("grid_")
                & (steps["start"] < step["end"])
                & (steps["end"] > step["start"])
            ]
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "cells": cells,
                    "dim": int(seal["dim"]),
                    "embed_seconds": seconds,
                    "cells_per_second": cells / seconds,
                    "step_seconds": float(step["seconds"]),
                    "usd": float(step["seconds"]) / 3600 * hourly_usd,
                    "shared_pod": len(heads) > 0,
                    "sealed_at_utc": seal["sealed_at_utc"],
                    "hourly_usd": hourly_usd,
                }
            )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect the embedding cost table.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seals", type=Path, default=Path("results/cache/sealed"))
    parser.add_argument("--log", type=Path, default=Path("results/logs/stage9d.log"))
    parser.add_argument("--compute", type=Path, default=Path("configs/compute.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis_stage9"))
    args = parser.parse_args(argv)
    hourly = float(read_yaml_mapping(args.compute)["gpu_hourly_usd"])
    table = collect(args.root, args.seals, args.log, hourly)
    table.to_parquet(args.out / f"{TABLE}.parquet", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
