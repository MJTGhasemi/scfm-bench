"""Forecast the GPU-hours and cost of the scGPT D1 pilot from the subset smoke runs (Stage 5).

Usage: uv run python scripts/forecast_scgpt_d1.py
Inputs: results/smoke_scgpt/v3/d1-pancreas__{ood,iid}__subset__seed0.json (measured), the
D1 split sizes, the R3 config and the grid shape. Two stated assumptions: a fixed overhead
per run (imports, loading, gene selection, tokenising) and a safety margin.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import yaml

OVERHEAD_S = 60.0  # assumption, per run
MARGIN = 1.5  # assumption, on the total
CAP_USD = 25.0  # MJ's cap for the D1 pilot
SMOKE = Path("results/smoke_scgpt/v3")


def main() -> None:
    hourly = yaml.safe_load(Path("configs/compute.yaml").read_text())["gpu_hourly_usd"]
    ft = yaml.safe_load(Path("configs/models/scgpt_finetune.yaml").read_text())["params"]
    exp = yaml.safe_load(Path("configs/experiment_scgpt_finetune.yaml").read_text())
    n_cand = len(ft["grid"]["lr"]) * len(ft["grid"]["class_weight"])
    seeds, ks = len(exp["seeds"]), len(exp["fewshot"]["ks"])
    m, sizes = {}, {}
    for s in ("ood", "iid"):
        m[s] = json.loads((SMOKE / f"d1-pancreas__{s}__subset__seed0.json").read_text())
        sides = pd.read_csv(f"data/splits/d1-pancreas/{s}.csv")["side"].value_counts()
        sizes[s] = {k: int(sides[k]) for k in ("train", "val", "test")}
    hours: dict[str, float] = {}
    r3 = 0.0
    for s in ("ood", "iid"):
        sp = m[s]["s_per_step"]
        pred = m[s]["val_predict_s"] / m[s]["n_val_cells"]
        steps = ft["epochs"] * math.ceil(sizes[s]["train"] / ft["batch_size"])
        cand = steps * sp + ft["epochs"] * sizes[s]["val"] * pred
        run = n_cand * cand + sizes[s]["test"] * pred + OVERHEAD_S
        print(
            f"R3 full data {s}: {steps} steps x {sp:.3f} s, {n_cand} candidates: "
            f"{run / 60:.1f} min/run"
        )
        r3 += seeds * run
    pred = m["ood"]["val_predict_s"] / m["ood"]["n_val_cells"]
    few = ft["few_shot_steps"] * m["ood"]["s_per_step"] + sizes["ood"]["test"] * pred + OVERHEAD_S
    print(f"R3 few-shot: {ft['few_shot_steps']} steps: {few / 60:.1f} min/run, {seeds * ks} runs")
    hours["R3"] = (r3 + seeds * ks * few) / 3600
    cells = sum(sizes["ood"].values())
    cps = min(m[s]["embed_cells_per_s"] for s in m)
    n_r12 = 2 * (2 * seeds + seeds * ks)
    hours["R1 + R2"] = (seeds * cells / cps + n_r12 * OVERHEAD_S) / 3600
    # MS reproduction: 7,059 training cells; per-step time taken as twice IID's (more tokens).
    ms_steps = ft["epochs"] * math.ceil(7059 / ft["batch_size"])
    hours["MS reproduction, 5 seeds"] = (
        5 * (ms_steps * 2 * m["iid"]["s_per_step"] + OVERHEAD_S) / 3600
    )
    for k, v in hours.items():
        print(f"{k}: {v:.2f} GPU-h, ${v * hourly:.2f}")
    total = sum(hours.values())
    print(
        f"Total: {total:.2f} GPU-h, ${total * hourly:.2f}; with x{MARGIN} margin "
        f"{total * MARGIN:.2f} GPU-h, ${total * MARGIN * hourly:.2f} (cap ${CAP_USD:.0f})"
    )
    if total * MARGIN * hourly > CAP_USD:
        raise SystemExit("forecast above the cap: stop and ask MJ")


if __name__ == "__main__":
    main()
