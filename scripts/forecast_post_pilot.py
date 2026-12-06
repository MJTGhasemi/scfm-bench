"""Forecast the cost of the post-pilot work before any of it runs (Stage 5, after the gate).

Usage: uv run python scripts/forecast_post_pilot.py
Prints one row per item and exits with status 1 if the total with the margin exceeds the
cap. Inputs: the D1 scGPT run records (results/runs), results/pilot/tokens.json, the
committed split files, configs/compute.yaml and configs/forecast_post_pilot.yaml.

Items:
- the main grid (scgpt-knn, scgpt-probe, scgpt-ft) on D2 and D3: `report.pilot.forecast`,
  the method docs/PILOT.md used;
- scgpt-ft-default on D1, D2 and D3, derived from the D1 scgpt-ft records. Full data: the
  run's time minus the five candidates the variant does not train (each candidate's
  seconds are in the record). Few-shot: the run's time outside training plus 10 epochs
  over the dataset's k-shot subset at the measured seconds per step. D2 and D3 are scaled
  with the same cell and token ratios as `report.pilot.forecast`;
- the rerun check (one stored D1 scgpt-ft run, measured), the throughput test, and pod
  time that is not a run (config).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_bench.config import read_yaml_mapping
from scfm_bench.report import pilot, tables

CONFIG = Path("configs/forecast_post_pilot.yaml")
RESULTS = Path("results/runs")
DEFAULT_MODEL = Path("configs/models/scgpt_finetune_default.yaml")
RERUN_ID_PREFIX = "d1-pancreas__ood__scgpt-ft__fine_tune__kfull__seed0__"
THROUGHPUT_RUNS = (("iid", None), ("ood", None), ("ood", 25))
THROUGHPUT_SEEDS = (0, 1, 2)


def _records() -> list[dict[str, Any]]:
    paths = sorted(RESULTS.glob("d1-pancreas__*__scgpt-ft__fine_tune__*/run.json"))
    records = [json.loads(p.read_text()) for p in paths]
    if len(records) != 35:
        raise ValueError(f"expected 35 D1 scgpt-ft records, found {len(records)}")
    return records


def _few_shot_cells(dataset_yaml: Path, seed: int, k: int) -> int:
    splits_dir = Path(read_yaml_mapping(dataset_yaml)["splits_dir"])
    table = pd.read_csv(splits_dir / "fewshot.csv")
    return int(((table["seed"] == seed) & (table["rank"] < k)).sum())


def default_variant_hours(record: dict[str, Any], dataset: str, tokens: dict[str, Any]) -> float:
    """Forecast GPU-hours of the scgpt-ft-default run matching one D1 scgpt-ft record."""
    params = read_yaml_mapping(DEFAULT_MODEL)["params"]
    lr, weight = params["grid"]["lr"][0], params["grid"]["class_weight"][0]
    split, seed, k = record["split"], record["seed"], record["k"]
    hours = float(record["gpu"]["gpu_hours"])
    entries = record["selection"]
    tok = (
        tokens[dataset][split]["finetune_tokens"] / tokens["d1-pancreas"][split]["finetune_tokens"]
    )
    if k is None:
        kept = [e for e in entries if e["params"] == {"lr": lr, "class_weight": weight}]
        if len(kept) != 1:
            raise ValueError(f"{record['run_id']}: no candidate lr={lr}, class_weight={weight}")
        dropped_s = sum(e["seconds"] for e in entries) - kept[0]["seconds"]
        d1_hours = hours - dropped_s / 3600
        d1, dx = (
            pilot._cells(pilot.DATASETS["d1-pancreas"], split),
            pilot._cells(pilot.DATASETS[dataset], split),
        )
        cells = (dx["train"] + dx["val"]) / (d1["train"] + d1["val"])
        return d1_hours * cells * tok
    (entry,) = entries
    s_per_step = entry["seconds"] / record["fit_info"]["total_steps"]
    outside_training = hours - entry["seconds"] / 3600
    n_cells = _few_shot_cells(pilot.DATASETS[dataset], seed, k)
    steps = params["epochs"] * math.ceil(n_cells / params["batch_size"])
    return (outside_training + steps * s_per_step / 3600) * tok


def main() -> None:
    cfg = read_yaml_mapping(CONFIG)
    hourly = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    tokens = json.loads(pilot.TOKENS_PATH.read_text())
    records = _records()
    rows: list[dict[str, Any]] = []

    main_grid = pilot.forecast(pilot.gpu_runs(RESULTS), tokens)
    for _, row in main_grid[main_grid["dataset"] != "d1-pancreas"].iterrows():
        rows.append(
            {
                "item": f"main grid {row['regime']} {row['dataset']}",
                "runs": int(row["runs"]),
                "hours": float(row["gpu_hours"]),
            }
        )
    for dataset in pilot.DATASETS:
        hours = sum(default_variant_hours(r, dataset, tokens) for r in records)
        rows.append({"item": f"scgpt-ft-default {dataset}", "runs": 35, "hours": hours})

    (rerun,) = [r for r in records if r["run_id"].startswith(RERUN_ID_PREFIX)]
    rows.append(
        {
            "item": "rerun check (D1 scgpt-ft OOD full seed 0)",
            "runs": 1,
            "hours": float(rerun["gpu"]["gpu_hours"]),
        }
    )
    sample = [
        r
        for r in records
        if r["seed"] in THROUGHPUT_SEEDS and (r["split"], r["k"]) in THROUGHPUT_RUNS
    ]
    one_level = sum(default_variant_hours(r, "d1-pancreas", tokens) for r in sample)
    levels = int(cfg["throughput_levels"])
    rows.append(
        {
            "item": f"throughput test ({levels} levels x {len(sample)} runs, upper bound)",
            "runs": levels * len(sample),
            "hours": levels * one_level,
        }
    )
    rows.append(
        {
            "item": "pod time outside runs (assumption)",
            "runs": 0,
            "hours": float(cfg["non_run_pod_hours"]),
        }
    )

    table = pd.DataFrame(rows)
    table["cost_usd"] = table["hours"] * hourly
    table["cost_usd_with_margin"] = table["cost_usd"] * float(cfg["margin"])
    total = table[["runs", "hours", "cost_usd", "cost_usd_with_margin"]].sum()
    table.loc[len(table)] = {"item": "total", **total.to_dict()}
    print(tables.to_markdown(table.round(2)))
    cap = float(cfg["cap_usd"])
    within = float(total["cost_usd_with_margin"]) <= cap
    print(
        f"\ncap ${cap:.2f}; forecast with margin ${float(total['cost_usd_with_margin']):.2f}"
        f" -> {'within the cap' if within else 'EXCEEDS THE CAP: stop'}"
    )
    print(
        "Hours assume one run at a time; concurrent runs can only shorten pod time if the"
        " throughput test shows a gain."
    )
    sys.exit(0 if within else 1)


if __name__ == "__main__":
    main()
