"""Forecast of the Stage 7 timing pass, printed before it starts (docs/DECISIONS.md, Stage 7).

Usage: uv run python scripts/forecast_timing.py [--without-k25]

Method. Each timing run is one OOD run, seed 0, with empty caches. Its forecast is the
`total_s` of the stored benchmark run with the same model, dataset and k, plus what that
stored run did not pay because of a cache:
- embedding models: the cells it read from the cache, times the seconds per cell of the
  same model's run on that dataset that embedded the most cells;
- scvi-lr: on a cache hit, the scVI training time of the stored full-data run (`scvi_s`).
Plus a fixed start-up overhead per run (`OVERHEAD_S`: interpreter, imports, data load not in
`total_s`). The stored baseline runs were made on the Mac several at a time and the FM runs
on earlier pods, so the speed of this pod is not known; the 1.5x margin is printed next to
the point estimate. MJ's rule: if the point forecast exceeds $10, the k=25 runs are dropped
first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scfm_bench.config import read_yaml_mapping

RUNS = Path("results/runs")
OVERHEAD_S = 30.0
MARGIN = 1.5
LIMIT_USD = 10.0
MODELS = (
    "majority",
    "lr",
    "pca-knn",
    "mlp",
    "lightgbm",
    "scvi-lr",
    "scgpt-knn",
    "scgpt-probe",
    "scgpt-ft",
    "scgpt-ft-default",
    "geneformer-knn",
    "geneformer-probe",
)
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")


def _records() -> list[dict[str, object]]:
    out = []
    for path in RUNS.glob("*__ood__*/run.json"):
        out.append(json.loads(path.read_text()))
    return out


def _embedding(record: dict[str, object]) -> dict[str, float] | None:
    info = record.get("fit_info") or {}
    assert isinstance(info, dict)
    emb = info.get("embedding")
    return emb if isinstance(emb, dict) else None


def forecast(with_k25: bool) -> list[tuple[str, str, str, float]]:
    records = _records()
    per_cell: dict[tuple[str, str], float] = {}
    for r in records:
        emb = _embedding(r)
        if emb and emb.get("cells_embedded", 0) > 0:
            key = (str(r["model"]).split("-")[0], str(r["dataset"]))
            rate = float(emb["embed_s"]) / float(emb["cells_embedded"])
            best = per_cell.get(key)
            if best is None or emb["cells_embedded"] > best[1]:  # type: ignore[index]
                per_cell[key] = (rate, emb["cells_embedded"])  # type: ignore[assignment]
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            for k in (None, 25) if with_k25 and model != "majority" else (None,):
                match = [
                    r
                    for r in records
                    if r["model"] == model
                    and r["dataset"] == dataset
                    and r["seed"] == 0
                    and r.get("k") == k
                ]
                if len(match) != 1:
                    raise SystemExit(f"expected one stored run for {model} {dataset} k={k}")
                r = match[0]
                seconds = float(r["timings"]["total_s"]) + OVERHEAD_S  # type: ignore[index]
                emb = _embedding(r)
                if emb and emb.get("cells_from_cache", 0) > 0:
                    rate = per_cell[(model.split("-")[0], dataset)][0]  # type: ignore[index]
                    seconds += float(emb["cells_from_cache"]) * rate
                info = r.get("fit_info") or {}
                if model == "scvi-lr" and isinstance(info, dict) and info.get("scvi_cache_hit"):
                    full = next(
                        x
                        for x in records
                        if x["model"] == model
                        and x["dataset"] == dataset
                        and x["seed"] == 0
                        and x.get("k") is None
                    )
                    seconds += float(full["fit_info"]["scvi_s"])  # type: ignore[index]
                rows.append((dataset, model, "full" if k is None else str(k), seconds))
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-k25", action="store_true")
    args = parser.parse_args(argv)
    hourly = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    rows = forecast(with_k25=not args.without_k25)
    print("dataset | model | k | forecast s")
    for dataset, model, k, seconds in rows:
        print(f"{dataset} | {model} | {k} | {seconds:.0f}")
    hours = sum(s for *_, s in rows) / 3600
    usd = hours * hourly
    print(
        f"timing pass: {len(rows)} runs, {hours:.2f} h, ${usd:.2f} point; "
        f"${usd * MARGIN:.2f} with the {MARGIN}x margin; limit ${LIMIT_USD:.2f}"
    )
    print("WITHIN the limit" if usd <= LIMIT_USD else "EXCEEDS the limit")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
