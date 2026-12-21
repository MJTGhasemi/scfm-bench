"""The gate forecast of sub-stage 9c (docs/PLAN_STAGE9.md, section 9).

Usage: uv run python scripts/stage9_gate_forecast.py

- UCE and TranscriptFormer embeddings: cells over the smoke's measured rate (the slowest
  dataset's, at the batch size of the configs).
- Geneformer and scGPT on D4: their measured embedding seconds per cell on D1 to D3 in the
  v1.0 run records (the slowest dataset's). scGPT samples genes per seed: five seeds.
- Head runs, several at a time as the plan assumes. Full-data probes: the six fits timed on
  this pod by scripts/stage9_head_timing.py (eight at a time, two threads each), scaled by
  embedding width, plus loading. All other head runs: the median v1.0 seconds without
  embedding time, plus Python start-up, over the number of jobs, times the plan's factor
  two for contention. scGPT's include its checkpoint load in every run. D1-donor uses D1's
  times (its training sides are smaller than D1's); D4 the larger of D1's and D2's.
- Spend so far is the pod's uptime times the price, from scripts/spend_guard.py.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spend_guard import COMPUTE, spend

from scfm_bench.config import read_yaml_mapping

CONFIG = Path("configs/forecast_stage9.yaml")
SMOKE = Path("results/smoke_stage9")
RUNS = Path("results/runs")
FAMILY = {"uce": "uce", "transcriptformer": "tf"}


def smoke_rate(family: str, batch_size: int, datasets: list[str]) -> float:
    """The lowest measured cells per second over the datasets."""
    rates = []
    for d in datasets:
        report = json.loads((SMOKE / f"{FAMILY[family]}_{d}.json").read_text())
        rates += [r["cells_per_second"] for r in report["results"] if r["batch_size"] == batch_size]
    if len(rates) != len(datasets) or None in rates:
        raise ValueError(f"no complete smoke of {family} at batch size {batch_size}")
    return min(rates)


def smoke_table(datasets: list[str]) -> None:
    """Every smoke row, as measured."""
    print("| Model | Dataset | Cells | Batch | Status | Peak allocated, GiB | Peak reserved, GiB "
          "| Cells/s | At UCE's maximum length: status, peak reserved GiB |\n"
          "|---|---|---:|---:|---|---:|---:|---:|---|")  # fmt: skip
    for family in FAMILY:
        for d in datasets:
            report = json.loads((SMOKE / f"{FAMILY[family]}_{d}.json").read_text())
            for r in report["results"]:
                rate = r["cells_per_second"]
                longest = r.get("at_pad_length")
                bound = (
                    f"{longest['status']}, {longest['peak_reserved_gib']:.1f}" if longest else "-"
                )
                print(
                    f"| {family} | {d} | {report['n_cells']} | {r['batch_size']} | {r['status']} "
                    f"| {r['peak_allocated_gib']:.1f} | {r['peak_reserved_gib']:.1f} "
                    f"| {'-' if rate is None else format(rate, '.1f')} | {bound} |"
                )
    print()


def v1_runs() -> list[dict[str, Any]]:
    """The v1.0 frozen-model run records."""
    out = []
    for path in RUNS.glob("**/run.json"):
        record = json.loads(path.read_text())
        name = record["model"]
        if record["status"] == "complete" and name in {
            "scgpt-knn", "scgpt-probe", "geneformer-knn", "geneformer-probe",
        }:  # fmt: skip
            out.append(record)
    return out


def embed_info(record: dict[str, Any]) -> tuple[float, int]:
    info = record["fit_info"]["embedding"]
    return float(info["embed_s"]), int(info["cells_embedded"])


def main() -> int:
    cfg = read_yaml_mapping(CONFIG)
    price = float(read_yaml_mapping(COMPUTE)["gpu_hourly_usd"])
    cells, dims = cfg["cells"], cfg["embedding_dim"]
    records = v1_runs()

    def per_cell(prefix: str) -> float:
        worst = 0.0
        for d in ("d1-pancreas", "d2-immune", "d3-ms"):
            pairs = [
                embed_info(r) for r in records
                if r["model"].startswith(prefix) and r["dataset"] == d
            ]  # fmt: skip
            seconds, n = sum(s for s, _ in pairs), sum(n for _, n in pairs)
            worst = max(worst, seconds / n if n else 0.0)
        return worst

    def head_s(model: str, dataset: str, few: bool) -> float:
        times = [
            r["timings"]["total_s"] - embed_info(r)[0] for r in records
            if r["model"] == model and r["dataset"] == dataset and (r["k"] is not None) == few
        ]  # fmt: skip
        return statistics.median(times) + float(cfg["startup_s"])

    rows: list[tuple[str, str, float]] = []
    datasets = list(cells)
    smoke_table(datasets)
    for family, size in cfg["batch_size"].items():
        rate = smoke_rate(family, size, datasets)
        n = sum(cells.values())
        rows.append((f"{family} embeddings, {n} cells", f"smoke: {rate:.1f} cells/s", n / rate))
    s = per_cell("geneformer")
    rows.append(("geneformer embeddings, D4", f"v1.0: {1 / s:.1f} cells/s", s * cells["d4-pbmc"]))
    s = per_cell("scgpt")
    rows.append(
        ("scgpt embeddings, D4, 5 seeds", f"v1.0: {1 / s:.1f} cells/s", 5 * s * cells["d4-pbmc"])
    )

    timing = json.loads((SMOKE / "head_timing.json").read_text())

    def run_h(model: str, dataset: str, few: bool, scale: float) -> float:
        """Pod hours of one head run when several share the machine."""
        jobs = float(cfg["jobs"]["scgpt" if model.startswith("scgpt") else "other"])
        other = head_s(model, dataset, few)
        if model.endswith("probe") and not few:
            fits = sum(f["fit_s"] for f in timing["fits"] if f["dataset"] == dataset)
            # Everything but the fit: the kNN run on the same data.
            other = head_s(model.replace("probe", "knn"), dataset, False)
            return (fits * scale / timing["jobs"] + other * cfg["contention"] / jobs) / 3600
        return other * scale * cfg["contention"] / jobs / 3600

    def new_splits(model: str, scale: float) -> float:
        d1 = 20 * run_h(model, "d1-pancreas", False, scale)
        d1 += 100 * run_h(model, "d1-pancreas", True, scale)
        return d1 + max(
            5 * run_h(model, d, False, scale) + 25 * run_h(model, d, True, scale)
            for d in ("d1-pancreas", "d2-immune")
        )

    def width(family: str) -> float:
        return float(dims[family] / dims["geneformer"])

    old = ("scgpt-knn", "scgpt-probe", "geneformer-knn", "geneformer-probe")
    block_b = sum(new_splits(m, 1.0) for m in old)
    heads = [(f"geneformer-{r}", width(f)) for f in cfg["batch_size"] for r in ("knn", "probe")]
    block_c = sum(new_splits(m, w) for m, w in heads)
    block_d = sum(
        10 * run_h(m, d, False, w) + 25 * run_h(m, d, True, w)
        for m, w in heads
        for d in ("d1-pancreas", "d2-immune", "d3-ms")
    )
    basis = "timed fits and v1.0 medians, several at a time"
    rows.append(("block B heads, 600 runs", basis, 3600 * block_b))
    rows.append(("block C heads, 600 runs", basis, 3600 * block_c))
    rows.append(("block D heads, 420 runs", basis, 3600 * block_d))
    rows.append(("scoring, pushes, time between jobs", "plan", 3600 * float(cfg["overhead_hours"])))

    usd_so_far, hours_so_far, _ = spend()
    print("| Item | Basis | Hours | USD |\n|---|---|---:|---:|")
    print(f"| 9c so far on this pod | uptime | {hours_so_far:.2f} | {usd_so_far:.2f} |")
    for name, why, seconds in rows:
        print(f"| {name} | {why} | {seconds / 3600:.2f} | {seconds / 3600 * price:.2f} |")
    confirmatory = hours_so_far + sum(x for _, _, x in rows) / 3600
    total = confirmatory + float(cfg["block_e_hours"])
    limits = (float(cfg["confirmatory_limit_usd"]), float(cfg["total_limit_usd"]))
    for name, hours, limit in (
        ("Confirmatory work", confirmatory, limits[0]),
        ("With block E", total, limits[1]),
    ):
        usd = hours * price
        print(f"| **{name}, point** | | **{hours:.2f}** | **{usd:.2f}** |")
        print(f"| {name}, with the {cfg['margin']} margin | | {hours * cfg['margin']:.2f} "
              f"| {usd * cfg['margin']:.2f} |")  # fmt: skip
        verdict = "under" if usd <= limit else "OVER"
        print(
            f"\n{name}: point ${usd:.2f} is {verdict} the gate's ${limit:.2f}.\n", file=sys.stderr
        )
    return 0 if confirmatory * price <= limits[0] and total * price <= limits[1] else 1


if __name__ == "__main__":
    raise SystemExit(main())
