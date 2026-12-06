"""docs/PILOT.md: the scGPT pilot readout on D1 (Stage 5), generated from result files.

Usage:
  python -m scfm_bench.report.pilot tokens   # once: tokens per cell, training cells only
  python -m scfm_bench.report.pilot write    # writes docs/PILOT.md

Sources, and nothing else: GPU fields of each scGPT `run.json` under `results/runs/`
(measured GPU-hours and cost), `results/summary.parquet` through `report/tables.py`
(scores), the saved predictions of the MS reproduction check (`repro/scgpt_ms.py`), and
`results/pilot/tokens.json`. That file holds the mean tokens per training cell of each
dataset and split, computed from training cells only (no labels, no model): the input
that scales the measured D1 GPU-hours to D2 and D3.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scfm_bench.config import compose_run_config, read_yaml_mapping
from scfm_bench.eval.summary import read_summary
from scfm_bench.report import tables

PILOT_DATASET = "d1-pancreas"
DATASETS = {
    "d1-pancreas": Path("configs/runs/d1-pancreas.dataset.yaml"),
    "d2-immune": Path("configs/runs/d2-immune.dataset.yaml"),
    "d3-ms": Path("configs/runs/d3-ms.dataset.yaml"),
}
SPLITS = ("ood", "iid")
SCGPT_MODELS = ("scgpt-knn", "scgpt-probe", "scgpt-ft")
REGIME_OF = {"scgpt-knn": "R1", "scgpt-probe": "R2", "scgpt-ft": "R3"}
FINETUNE_CONFIG = Path("configs/models/scgpt_finetune.yaml")
EMBED_CONFIG = Path("configs/models/scgpt_knn.yaml")
TOKENS_PATH = Path("results/pilot/tokens.json")
DOC_PATH = Path("docs/PILOT.md")
REPRO_CONFIG = Path("configs/repro/scgpt_ms.yaml")
MARGIN = 1.5
DECIMALS = 3


# --- tokens per cell (training cells only) ------------------------------------------------


def _tokens_for(dataset_yaml: Path, split: str) -> dict[str, float]:
    """Mean tokens per training cell for R3 (expressed among the HVGs) and R1/R2 (capped)."""
    from scfm_bench.models.scgpt import genes as gm
    from scfm_bench.models.scgpt.models import select_hvgs_raw
    from scfm_bench.runner import load_dataset

    config = compose_run_config(dataset_yaml, FINETUNE_CONFIG, split=split, regime="fine_tune")
    loaded = load_dataset(config, 0)
    train = loaded.adata[list(loaded.split.train)].copy()
    params = read_yaml_mapping(FINETUNE_CONFIG)["params"]
    ckpt = params["checkpoint"]
    vocab = gm.read_vocab(Path(ckpt["checkpoint_dir"]) / "vocab.json")
    info = gm.read_gene_info(Path(ckpt["gene_info_path"]))
    collapsed = gm.collapse_counts(train, gm.gene_tokens(train, vocab, info))
    hvgs = select_hvgs_raw(
        collapsed.counts, collapsed.tokens, params["n_hvg"], params["hvg_flavor"]
    )
    position = {g: j for j, g in enumerate(collapsed.tokens)}
    in_hvgs = collapsed.counts[:, [position[g] for g in hvgs]]
    embed_max = read_yaml_mapping(EMBED_CONFIG)["params"]["embedding"]["max_len"]
    expressed = np.asarray(collapsed.counts.getnnz(axis=1)).ravel()
    return {
        "n_train": int(train.n_obs),
        "finetune_tokens": float(np.mean(in_hvgs.getnnz(axis=1)) + 1),
        "embed_tokens": float(np.mean(np.minimum(expressed, embed_max - 1)) + 1),
    }


def compute_tokens(path: Path = TOKENS_PATH) -> dict[str, Any]:
    out = {
        name: {split: _tokens_for(yaml_path, split) for split in SPLITS}
        for name, yaml_path in DATASETS.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


# --- measured GPU use ----------------------------------------------------------------------


def gpu_runs(results_dir: Path, dataset: str = PILOT_DATASET) -> pd.DataFrame:
    """One row per complete scGPT run of `dataset`, from its run.json GPU fields."""
    rows = []
    for record_path in sorted(results_dir.glob(f"{dataset}__*/run.json")):
        record = json.loads(record_path.read_text())
        if record.get("model") not in SCGPT_MODELS or record.get("status") != "complete":
            continue
        gpu = record.get("gpu")
        if not gpu:
            raise ValueError(f"{record_path} is an scGPT run without GPU fields")
        embed_s = record.get("fit_info", {}).get("embedding", {}).get("embed_s", 0.0)
        rows.append(
            {
                "model": record["model"],
                "regime": REGIME_OF[record["model"]],
                "split": record["split"],
                "k": "full" if record["k"] is None else str(record["k"]),
                "seed": record["seed"],
                "gpu_hours": gpu["gpu_hours"],
                "cost_usd": gpu["cost_usd"],
                "peak_memory_reserved_gb": gpu["peak_memory_reserved_gb"],
                "embed_hours": embed_s / 3600,
            }
        )
    return pd.DataFrame(rows)


def per_run_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Measured GPU-hours per run, by regime, split and k: mean, min, max over seeds."""
    keys = ["regime", "model", "split", "k"]
    stats = runs.groupby(keys).agg(
        runs=("gpu_hours", "size"),
        gpu_hours_mean=("gpu_hours", "mean"),
        gpu_hours_min=("gpu_hours", "min"),
        gpu_hours_max=("gpu_hours", "max"),
        cost_usd_total=("cost_usd", "sum"),
        peak_memory_reserved_gb_max=("peak_memory_reserved_gb", "max"),
    )
    stats = stats.reset_index()
    stats["_k"] = [math.inf if k == "full" else int(k) for k in stats["k"]]
    return stats.sort_values(["regime", "split", "_k"]).drop(columns="_k").round(4)


# --- forecast ------------------------------------------------------------------------------


def _cells(dataset_yaml: Path, split: str) -> dict[str, int]:
    """Cells per side of a split, from the committed split file (no labels)."""
    splits_dir = Path(read_yaml_mapping(dataset_yaml)["splits_dir"])
    sides = pd.read_csv(splits_dir / f"{split}.csv")["side"].value_counts()
    return {side: int(sides.get(side, 0)) for side in ("train", "val", "test")}


def forecast(runs: pd.DataFrame, tokens: dict[str, Any]) -> pd.DataFrame:
    """GPU-hours for each dataset's scGPT grid, scaled from the measured D1 runs.

    R3 full data: steps scale with training cells and step time with fine-tuning tokens
    per cell; validation with validation cells. R3 few-shot: a fixed number of steps, so
    only tokens per cell. R1 and R2: the measured embedding time scales with all cells of
    the dataset and embedding tokens per cell; the rest of each run (loading, fitting the
    kNN or probe) is taken as the same as on D1.
    """
    base = tokens[PILOT_DATASET]
    rows = []
    for name, yaml_path in DATASETS.items():
        cells = {split: _cells(yaml_path, split) for split in SPLITS}
        total_cells = sum(cells["ood"].values())
        d1_cells = sum(_cells(DATASETS[PILOT_DATASET], "ood").values())
        for regime, group in runs.groupby("regime"):
            hours = 0.0
            for _, run in group.iterrows():
                split = run["split"]
                tok = tokens[name][split]
                if regime == "R3":
                    tok_ratio = tok["finetune_tokens"] / base[split]["finetune_tokens"]
                    if run["k"] == "full":
                        d1 = _cells(DATASETS[PILOT_DATASET], split)
                        cell_ratio = (cells[split]["train"] + cells[split]["val"]) / (
                            d1["train"] + d1["val"]
                        )
                        hours += run["gpu_hours"] * cell_ratio * tok_ratio
                    else:
                        hours += run["gpu_hours"] * tok_ratio
                else:
                    tok_ratio = tok["embed_tokens"] / base[split]["embed_tokens"]
                    embed = run["embed_hours"] * (total_cells / d1_cells) * tok_ratio
                    hours += (run["gpu_hours"] - run["embed_hours"]) + embed
            rows.append({"dataset": name, "regime": regime, "runs": len(group), "gpu_hours": hours})
    table = pd.DataFrame(rows)
    hourly = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    table["cost_usd"] = table["gpu_hours"] * hourly
    table["cost_usd_with_margin"] = table["cost_usd"] * MARGIN
    return table.round(2)


# --- the document --------------------------------------------------------------------------


def _scores(summary: pd.DataFrame) -> tuple[str, str, str]:
    d1 = summary[summary["dataset"] == PILOT_DATASET]
    results = tables.results_table(d1)
    efficiency = tables.label_efficiency_table(d1)
    gaps = tables.robustness_gap_results(d1)
    return tables.to_markdown(results), tables.to_markdown(efficiency), tables.to_markdown(gaps)


def _repro() -> tuple[str, float | None]:
    from scfm_bench.repro import scgpt_ms

    cfg = scgpt_ms.load_config(REPRO_CONFIG)
    scores = scgpt_ms.score(cfg)
    hours = 0.0
    for seed in scores["seed"] if len(scores) else []:
        record = json.loads((cfg.results_dir / f"seed{int(seed)}" / "run.json").read_text())
        hours += record["fit_s"] / 3600
    return scgpt_ms.render(cfg, scores), (hours if len(scores) else None)


def render(results_dir: Path, summary_path: Path) -> str:
    runs = gpu_runs(results_dir)
    tokens = json.loads(TOKENS_PATH.read_text())
    hourly = float(read_yaml_mapping(Path("configs/compute.yaml"))["gpu_hourly_usd"])
    per_run = per_run_table(runs)
    by_regime = runs.groupby("regime").agg(
        runs=("gpu_hours", "size"), gpu_hours=("gpu_hours", "sum"), cost_usd=("cost_usd", "sum")
    )
    total_h, total_usd = float(runs["gpu_hours"].sum()), float(runs["cost_usd"].sum())
    fc = forecast(runs, tokens)
    tok_rows = [
        {"dataset": d, "split": s, **v}
        for d, by_split in tokens.items()
        for s, v in by_split.items()
    ]
    results_md, efficiency_md, gaps_md = _scores(read_summary(summary_path))
    repro_md, repro_h = _repro()
    repro_line = (
        "No reproduction run is complete."
        if repro_h is None
        else f"Fine-tuning time of the reproduction runs: {repro_h:.{DECIMALS}f} GPU-hours, "
        f"${repro_h * hourly:.2f} (fit time only; these records carry no GPU block)."
    )
    later = fc[fc["dataset"] != PILOT_DATASET]
    later_h = float(later["gpu_hours"].sum())
    return f"""# scGPT pilot on D1 (Stage 5)

Generated by `python -m scfm_bench.report.pilot write` from `results/runs/*/run.json`
(GPU fields), `results/summary.parquet` (scores, through `report/tables.py`), the saved
predictions of the MS reproduction check and `results/pilot/tokens.json`. Do not edit by
hand. Rules and sources are in `docs/DECISIONS.md` (Stage 5). The GPU was an RTX 4090 at
${hourly:.2f} per hour; GPU-hours are each run's wall-clock time, Python start-up excluded.

## Measured GPU use on D1

Total over {len(runs)} scGPT runs: {total_h:.{DECIMALS}f} GPU-hours, ${total_usd:.2f}.

{tables.to_markdown(by_regime.reset_index().round(4))}

Per run, by regime, split and training budget (over seeds):

{tables.to_markdown(per_run)}

## Forecast for D2 and D3

Scaled from the measured D1 runs (method in `report/pilot.py`, `forecast`), with the
same grid: three regimes, two splits, five seeds, five few-shot budgets. D1's row is the
method applied to D1 itself, so it should equal the measured total. The margin column
multiplies by {MARGIN}. D3's tokens assume the gene handling proposed in DECISIONS
(Ensembl IDs through `gene_info.csv`), which MJ has not yet approved.

{tables.to_markdown(fc)}

D2 and D3 together: {later_h:.2f} GPU-hours, ${later_h * hourly:.2f}, or
${later_h * hourly * MARGIN:.2f} with the margin.

Mean tokens per training cell (training cells only; R3: genes expressed among the 3,000
selected, plus `<cls>`; R1 and R2: expressed vocabulary genes, capped as in embedding):

{tables.to_markdown(pd.DataFrame(tok_rows).round(1))}

## D1 results next to the baselines

Whole test set, mean and spread over seeds (`report/tables.py`, `results_table`):

{results_md}

OOD macro-F1 by training budget (`label_efficiency_table`):

{efficiency_md}

Robustness gap, IID minus OOD macro-F1 on matching classes (`robustness_gap_results`):

{gaps_md}

## Reproduction check (not part of the benchmark)

scGPT fine-tuned on the authors' copy of the MS dataset with their split, scored with
their metrics from saved predictions (`repro/scgpt_ms.py`). The published value is the
annotation tutorial's saved output; the paper's own number could not be read (DECISIONS).

{repro_md}

{repro_line}

## Pilot gate

D2 and D3 have not been started. Waiting for MJ's decision.
"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The scGPT pilot readout (docs/PILOT.md).")
    parser.add_argument("command", choices=["tokens", "write"])
    parser.add_argument("--results-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.parquet"))
    args = parser.parse_args(argv)
    if args.command == "tokens":
        print(json.dumps(compute_tokens(), indent=2))
        return
    text = render(args.results_dir, args.summary)
    DOC_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
