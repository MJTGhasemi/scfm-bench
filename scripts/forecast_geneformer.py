"""Forecast the cost of Stage 6 (Geneformer R1 and R2 on D1, D2, D3) before any real run.

Usage: uv run python scripts/forecast_geneformer.py [--config configs/forecast_geneformer.yaml]
           [--head-time-scale X] [--calibrate-on DATASET]

`--head-time-scale` replaces the config's factor; 1.0 takes scGPT's per-run times as they
are (docs/DECISIONS.md, Stage 6, forecast).

`--calibrate-on DATASET` re-forecasts after that dataset's Geneformer grid is complete
(MJ, 2026-12-09: re-forecast from the measured D1 times). The calibrated dataset is
already paid for (it is in the spend so far) and is not forecast again. For the others:
- head time scale per regime = measured Geneformer head seconds (run time minus embedding
  time) / scGPT head seconds, both on the calibrated dataset;
- per-run overhead = median gap between consecutive Geneformer runs on the calibrated
  dataset (start of the next run minus start and run time of this one);
- embedding hours = smoke estimate x (measured embedding seconds / smoke estimate) on the
  calibrated dataset.

Inputs: the throughput smoke files (measured embedding speed), the scGPT R1 and R2 run
records of the same datasets (head time per run), the spend so far, and the assumptions in
the config. Prints one line per dataset and regime and the total against MJ's launch stop.
Reads no score and no prediction.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spend_guard import spend

from scfm_bench.config import read_yaml_mapping

DATASETS: tuple[str, ...] = ("d1-pancreas", "d2-immune", "d3-ms")
REGIMES = {"knn": "scgpt-knn", "probe": "scgpt-probe"}
GENEFORMER = {"knn": "geneformer-knn", "probe": "geneformer-probe"}
EXPECTED_RUNS = 35


def _records(dataset: str, model: str) -> list[dict[str, Any]]:
    paths = Path("results/runs").glob(f"{dataset}__*__{model}__*/run.json")
    return [json.loads(path.read_text()) for path in paths]


def _embed_s(record: dict[str, Any]) -> float:
    return float(record.get("fit_info", {}).get("embedding", {}).get("embed_s", 0.0))


def head_seconds(dataset: str, scgpt_model: str) -> tuple[int, float]:
    """(runs, summed run time minus embedding time) over the scGPT records of one grid."""
    records = _records(dataset, scgpt_model)
    return len(records), sum(float(r["timings"]["total_s"]) - _embed_s(r) for r in records)


def smoke_embed_hours(cfg: dict[str, Any], dataset: str, batch: int) -> float:
    """Embedding hours for all cells of a dataset, from its throughput smoke file."""
    smoke = json.loads((Path(cfg["smoke_dir"]) / f"throughput_{dataset}.json").read_text())
    point = next(r for r in smoke["results"] if r["batch_size"] == batch)
    if point["status"] != "ok":
        raise SystemExit(f"{dataset}: batch size {batch} did not run ({point['status']})")
    tokens = smoke["tokens_all_cells"]["mean"] / smoke["sample_mean_tokens"]
    return float(smoke["n_cells_dataset"] / point["cells_per_second"] * tokens / 3600)


def calibration(cfg: dict[str, Any], dataset: str, batch: int) -> dict[str, float]:
    """Head scales per regime, per-run overhead and embedding factor measured on `dataset`."""
    out: dict[str, float] = {}
    gaps: list[float] = []
    embed_s = 0.0
    for regime, model in GENEFORMER.items():
        records = sorted(_records(dataset, model), key=lambda r: r["started_at_utc"])
        if len(records) != EXPECTED_RUNS:
            raise SystemExit(f"{dataset}: expected {EXPECTED_RUNS} {model}, found {len(records)}")
        measured = sum(float(r["timings"]["total_s"]) - _embed_s(r) for r in records)
        out[f"scale_{regime}"] = measured / head_seconds(dataset, REGIMES[regime])[1]
        embed_s += sum(_embed_s(r) for r in records)
        for this, nxt in itertools.pairwise(records):
            start = dt.datetime.fromisoformat(this["started_at_utc"])
            gap = (dt.datetime.fromisoformat(nxt["started_at_utc"]) - start).total_seconds()
            gaps.append(gap - float(this["timings"]["total_s"]))
    out["overhead_s"] = statistics.median(gaps)
    out["embed_factor"] = embed_s / 3600 / smoke_embed_hours(cfg, dataset, batch)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/forecast_geneformer.yaml"))
    parser.add_argument("--head-time-scale", type=float, default=None)
    parser.add_argument("--calibrate-on", choices=DATASETS, default=None)
    args = parser.parse_args()
    cfg = read_yaml_mapping(args.config)
    if args.head_time_scale is not None:
        cfg["head_time_scale"] = args.head_time_scale
    price = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    batch = int(read_yaml_mapping(Path(cfg["model_config"]))["params"]["embedding"]["batch_size"])
    scales = {r: float(cfg["head_time_scale"]) for r in REGIMES}
    overhead, embed_factor, datasets = float(cfg["run_overhead_s"]), 1.0, DATASETS
    if args.calibrate_on:
        cal = calibration(cfg, args.calibrate_on, batch)
        scales = {r: cal[f"scale_{r}"] for r in REGIMES}
        overhead, embed_factor = cal["overhead_s"], cal["embed_factor"]
        datasets = DATASETS[DATASETS.index(args.calibrate_on) + 1 :]
    spent, uptime, _ = spend()
    print(
        f"spent so far: {uptime:.2f} h, ${spent:.2f}; embedding batch size {batch}; "
        f"head time scale knn {scales['knn']:.3f}, probe {scales['probe']:.3f}; "
        f"overhead {overhead:.1f} s per run; embedding factor {embed_factor:.3f}"
        + (f" (calibrated on {args.calibrate_on})" if args.calibrate_on else "")
    )
    print("dataset | item | runs | hours | usd")
    hours_total = 0.0
    for dataset in datasets:
        embed_h = smoke_embed_hours(cfg, dataset, batch) * embed_factor
        print(f"{dataset} | embed all cells once | - | {embed_h:.2f} | {embed_h * price:.2f}")
        hours_total += embed_h
        for regime, scgpt in REGIMES.items():
            runs, seconds = head_seconds(dataset, scgpt)
            if runs != EXPECTED_RUNS:
                raise SystemExit(f"{dataset}: expected {EXPECTED_RUNS} {scgpt}, found {runs}")
            h = (seconds * scales[regime] + runs * overhead) / 3600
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
