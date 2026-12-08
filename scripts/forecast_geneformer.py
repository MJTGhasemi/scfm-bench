"""Forecast the cost of Stage 6 (Geneformer R1 and R2 on D1, D2, D3) before any real run.

Usage: uv run python scripts/forecast_geneformer.py [--config configs/forecast_geneformer.yaml]
           [--head-time-scale X]

`--head-time-scale` replaces the config's factor; 1.0 takes scGPT's per-run times as they
are (docs/DECISIONS.md, Stage 6, forecast).

Inputs: the throughput smoke files (measured embedding speed), the scGPT R1 and R2 run
records of the same datasets (head time per run), the spend so far, and the assumptions in
the config. Prints one line per dataset and regime and the total against MJ's launch stop.
Reads no score and no prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spend_guard import spend

from scfm_bench.config import read_yaml_mapping

DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
REGIMES = {"knn": "scgpt-knn", "probe": "scgpt-probe"}


def head_seconds(dataset: str, scgpt_model: str) -> tuple[int, float]:
    """(runs, summed run time minus embedding time) over the scGPT records of one grid."""
    runs, total = 0, 0.0
    for path in Path("results/runs").glob(f"{dataset}__*__{scgpt_model}__*/run.json"):
        record = json.loads(path.read_text())
        embed = float(record.get("fit_info", {}).get("embedding", {}).get("embed_s", 0.0))
        total += float(record["timings"]["total_s"]) - embed
        runs += 1
    return runs, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/forecast_geneformer.yaml"))
    parser.add_argument("--head-time-scale", type=float, default=None)
    args = parser.parse_args()
    cfg = read_yaml_mapping(args.config)
    if args.head_time_scale is not None:
        cfg["head_time_scale"] = args.head_time_scale
    price = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    batch = int(read_yaml_mapping(Path(cfg["model_config"]))["params"]["embedding"]["batch_size"])
    spent, uptime, _ = spend()
    print(
        f"spent so far: {uptime:.2f} h, ${spent:.2f}; embedding batch size {batch}; "
        f"head time scale {float(cfg['head_time_scale'])}"
    )
    print("dataset | item | runs | hours | usd")
    hours_total = 0.0
    for dataset in DATASETS:
        smoke = json.loads((Path(cfg["smoke_dir"]) / f"throughput_{dataset}.json").read_text())
        point = next(r for r in smoke["results"] if r["batch_size"] == batch)
        if point["status"] != "ok":
            raise SystemExit(f"{dataset}: batch size {batch} did not run ({point['status']})")
        tokens = smoke["tokens_all_cells"]["mean"] / smoke["sample_mean_tokens"]
        embed_h = smoke["n_cells_dataset"] / point["cells_per_second"] * tokens / 3600
        print(f"{dataset} | embed all cells once | - | {embed_h:.2f} | {embed_h * price:.2f}")
        hours_total += embed_h
        for regime, scgpt in REGIMES.items():
            runs, seconds = head_seconds(dataset, scgpt)
            if runs != 35:
                raise SystemExit(f"{dataset}: expected 35 {scgpt} records, found {runs}")
            h = (
                seconds * float(cfg["head_time_scale"]) + runs * float(cfg["run_overhead_s"])
            ) / 3600
            print(f"{dataset} | {regime} heads | {runs} | {h:.2f} | {h * price:.2f}")
            hours_total += h
    other = float(cfg["non_run_pod_hours"])
    print(f"all | scoring, pushes, checks | - | {other:.2f} | {other * price:.2f}")
    hours_total += other
    remaining = hours_total * price
    margin = float(cfg["margin"])
    print(
        f"remaining: {hours_total:.2f} h, ${remaining:.2f} "
        f"(${remaining * margin:.2f} with the {margin}x margin)"
    )
    total, total_margin = spent + remaining, spent + remaining * margin
    print(
        f"stage total: ${total:.2f} point, ${total_margin:.2f} with margin; "
        f"launch stop ${cfg['launch_stop_usd']:.2f}, hard stop ${cfg['hard_stop_usd']:.2f}"
    )
    print(
        "WITHIN the launch stop"
        if total <= float(cfg["launch_stop_usd"])
        else "EXCEEDS the launch stop"
    )


if __name__ == "__main__":
    main()
