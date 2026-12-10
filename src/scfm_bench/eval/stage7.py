"""Stage 7 comparisons from saved predictions (docs/DECISIONS.md, Stage 7, analysis plan).

Usage: python -m scfm_bench.eval.stage7 --runs results/runs --out results/analysis [--jobs n]

Every number here is computed from saved predictions read through `eval/score.py`'s
`load_run` (which checks each file against the hash in its `run.json`); test labels are
read nowhere else. The outputs are small parquet tables under `--out`; `report/stage7.py`
turns them into the report's tables, verdicts and figures without reading any label.

Intervals are the two-level bootstrap of `eval/hierarchical.py`: seeds and test cells,
10,000 replicates, generator seed 20261209, 95% percentile intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval.score import load_run, read_record
from scfm_bench.eval.summary import discover_runs
from scfm_bench.splits.files import read_split

logger = logging.getLogger(__name__)

N_RESAMPLES = 10_000
SEED = 20261209
CONFIDENCE = 0.95
ALPHA = 0.05
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
BASELINES = ("lr", "pca-knn", "mlp", "lightgbm", "scvi-lr")
B1 = "lr"
FM_PRIMARY = ("scgpt-ft", "scgpt-ft-default", "scgpt-probe", "geneformer-probe")
FM_ALL = (*FM_PRIMARY, "scgpt-knn", "geneformer-knn")
SCGPT_FT = ("scgpt-ft", "scgpt-ft-default")
KS: tuple[int | None, ...] = (5, 10, 25, 50, 100, None)
FEW_SHOT = (5, 10, 25)
LARGE = (50, 100, None)
H1_MARGIN = 0.02
CHUNK = 6


def k_label(k: int | None) -> str:
    return "full" if k is None else str(k)


def stream(dataset: str, side: str) -> int:
    return 10 * (DATASETS.index(dataset) + 1) + {"ood": 1, "iid": 2, "seeds": 3}[side]


def index_runs(runs_dir: Path) -> pd.DataFrame:
    """One row per complete run: coordinates and predictions hash (records only)."""
    rows = []
    for run_dir in discover_runs(runs_dir):
        r = read_record(run_dir)
        rows.append(
            {
                "run_dir": str(run_dir),
                "dataset": r.dataset,
                "split": r.split,
                "model": r.model,
                "k": k_label(r.k),
                "seed": r.seed,
                "sha": r.predictions_sha256,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class _Task:
    run_dirs: tuple[str, ...]
    classes: tuple[str, ...]
    stream: int
    per_class: tuple[bool, ...]
    n_resamples: int


def _work(task: _Task) -> list[hb.RunReplicates]:
    runs = [load_run(Path(d)) for d in task.run_dirs]
    return hb.run_replicates(
        runs,
        task.classes,
        n_resamples=task.n_resamples,
        seed=SEED,
        stream=task.stream,
        per_class=task.per_class,
    )


def ood_classes(index: pd.DataFrame, dataset: str) -> tuple[str, ...]:
    """Classes with test support in the dataset's OOD test set (the scorer's rule)."""
    first = index[(index["dataset"] == dataset) & (index["split"] == "ood")].iloc[0]
    run = load_run(Path(first["run_dir"]))
    counts = np.bincount(run.y_true, minlength=len(run.labels))
    return tuple(label for label, n in zip(run.labels, counts, strict=True) if n > 0)


def compute_replicates(
    index: pd.DataFrame, jobs: int, n_resamples: int
) -> dict[tuple[str, str, str], hb.RunReplicates]:
    """Replicates for every run, keyed by (dataset, split, predictions hash).

    Runs with identical predictions (deterministic seeds) are computed once. IID runs are
    scored over the classes of the dataset's OOD test set (the robustness-gap scope).
    """
    tasks: list[tuple[tuple[str, str], list[str], _Task]] = []
    for dataset in DATASETS:
        classes = ood_classes(index, dataset)
        for split in ("ood", "iid"):
            rows = index[(index["dataset"] == dataset) & (index["split"] == split)]
            unique = rows.drop_duplicates("sha")
            per_class_sha = (
                set(rows.loc[(rows["k"] == "full") & rows["model"].isin([B1, *FM_PRIMARY]), "sha"])
                if split == "ood"
                else set()
            )
            shas = unique["sha"].tolist()
            dirs = unique["run_dir"].tolist()
            for start in range(0, len(shas), CHUNK):
                chunk_shas = shas[start : start + CHUNK]
                task = _Task(
                    run_dirs=tuple(dirs[start : start + CHUNK]),
                    classes=classes,
                    stream=stream(dataset, split),
                    per_class=tuple(s in per_class_sha for s in chunk_shas),
                    n_resamples=n_resamples,
                )
                tasks.append(((dataset, split), chunk_shas, task))
    out: dict[tuple[str, str, str], hb.RunReplicates] = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [(key, shas, pool.submit(_work, task)) for key, shas, task in tasks]
        for i, (key, shas, future) in enumerate(futures):
            for sha, rep in zip(shas, future.result(), strict=True):
                out[(key[0], key[1], sha)] = rep
            logger.info("replicates: task %d of %d done (%s %s)", i + 1, len(futures), *key)
    return out


@dataclass(frozen=True)
class Row:
    point: float
    reps: np.ndarray
    n_seeds: int
    deterministic: bool
    runs: tuple[hb.RunReplicates, ...]


def build_rows(
    index: pd.DataFrame,
    reps: dict[tuple[str, str, str], hb.RunReplicates],
    draws: dict[str, np.ndarray],
) -> dict[tuple[str, str, str, str], Row]:
    """Rows keyed by (dataset, split, k label, model), seeds in order."""
    rows: dict[tuple[str, str, str, str], Row] = {}
    for key, group in index.groupby(["dataset", "split", "k", "model"]):
        dataset, split, k, model = (str(part) for part in key)
        group = group.sort_values("seed")
        runs = tuple(reps[(dataset, split, sha)] for sha in group["sha"])
        point, row_reps = hb.row_replicates(runs, draws[dataset])
        rows[(dataset, split, k, model)] = Row(
            point=point,
            reps=row_reps,
            n_seeds=len(runs),
            deterministic=group["sha"].nunique() == 1,
            runs=runs,
        )
    return rows


def _est(prefix: str, e: hb.Estimate) -> dict[str, Any]:
    out = {f"{prefix}": e.estimate, f"{prefix}_low": e.low, f"{prefix}_high": e.high}
    if e.p is not None:
        out[f"{prefix}_p"] = e.p
    return out


def rows_table(rows: dict[tuple[str, str, str, str], Row]) -> pd.DataFrame:
    """Seed mean and two-level interval of every row (IID rows over the OOD classes)."""
    records = []
    for (dataset, split, k, model), row in rows.items():
        e = hb.interval(row.point, row.reps, CONFIDENCE)
        records.append(
            {
                "dataset": dataset,
                "split": split,
                "k": k,
                "model": model,
                "seeds": row.n_seeds,
                "deterministic": row.deterministic,
                "scope": "test" if split == "ood" else "ood_classes",
                **_est("macro_f1", e),
            }
        )
    return pd.DataFrame(records)


def _decision(diff: float, p_adj: float) -> str:
    if p_adj > ALPHA:
        return "no difference shown"
    return "FM better" if diff > 0 else "B1 better"


def primary_table(
    rows: dict[tuple[str, str, str, str], Row], datasets: Sequence[str] = DATASETS
) -> pd.DataFrame:
    """Point 1: each primary FM row minus B1, OOD, every k; Holm within each dataset."""
    records = []
    for dataset in datasets:
        block = []
        for k in map(k_label, KS):
            base = rows[(dataset, "ood", k, B1)]
            for model in FM_PRIMARY:
                fm = rows[(dataset, "ood", k, model)]
                e = hb.difference(fm.point - base.point, fm.reps - base.reps, CONFIDENCE)
                block.append({"dataset": dataset, "k": k, "model": model, **_est("diff", e)})
        adjusted = hb.holm([r["diff_p"] for r in block])
        for r, p_adj in zip(block, adjusted, strict=True):
            r["diff_p_holm"] = p_adj
            r["decision"] = _decision(r["diff"], p_adj)
        records.extend(block)
    return pd.DataFrame(records)


def secondary_table(rows: dict[tuple[str, str, str, str], Row]) -> pd.DataFrame:
    """Point 2 (post hoc, descriptive): each FM row minus the strongest baseline per cell."""
    records = []
    for dataset in DATASETS:
        for k in map(k_label, KS):
            best = max(BASELINES, key=lambda m: rows[(dataset, "ood", k, m)].point)
            base = rows[(dataset, "ood", k, best)]
            for model in FM_ALL:
                fm = rows[(dataset, "ood", k, model)]
                e = hb.interval(fm.point - base.point, fm.reps - base.reps, CONFIDENCE)
                records.append(
                    {
                        "dataset": dataset,
                        "k": k,
                        "model": model,
                        "strongest_baseline": best,
                        **_est("diff", e),
                    }
                )
    return pd.DataFrame(records)


def h1_table(
    rows: dict[tuple[str, str, str, str], Row], datasets: Sequence[str] = DATASETS
) -> pd.DataFrame:
    """H1 inputs: at full data on OOD, comparator minus B1 for best FM and both scGPT FTs."""
    records = []
    for dataset in datasets:
        best = max(FM_ALL, key=lambda m: rows[(dataset, "ood", "full", m)].point)
        base = rows[(dataset, "ood", "full", B1)]
        for model in dict.fromkeys([best, *SCGPT_FT]):
            fm = rows[(dataset, "ood", "full", model)]
            e = hb.difference(fm.point - base.point, fm.reps - base.reps, CONFIDENCE)
            roles = (["best FM"] if model == best else []) + (
                ["scGPT fine-tune variant"] if model in SCGPT_FT else []
            )
            records.append(
                {"dataset": dataset, "model": model, "role": " and ".join(roles), **_est("diff", e)}
            )
    return pd.DataFrame(records)


def h2_table(rows: dict[tuple[str, str, str, str], Row]) -> pd.DataFrame:
    """H2 contrast: mean advantage over B1 at k <= 25 minus mean advantage at k >= 50."""
    records = []
    for dataset in DATASETS:
        for model in FM_PRIMARY:
            adv = {}
            for k in map(k_label, KS):
                fm, base = rows[(dataset, "ood", k, model)], rows[(dataset, "ood", k, B1)]
                adv[k] = (fm.point - base.point, fm.reps - base.reps)
            small = [adv[k_label(k)] for k in FEW_SHOT]
            large = [adv[k_label(k)] for k in LARGE]
            point = np.mean([p for p, _ in small]) - np.mean([p for p, _ in large])
            reps = np.mean([r for _, r in small], axis=0) - np.mean([r for _, r in large], axis=0)
            e = hb.difference(float(point), reps, CONFIDENCE)
            best_k = max(adv, key=lambda k: adv[k][0])
            records.append(
                {
                    "dataset": dataset,
                    "model": model,
                    **_est("contrast", e),
                    "k_largest_advantage": best_k,
                    "largest_advantage": adv[best_k][0],
                }
            )
    return pd.DataFrame(records)


def gap_tables(
    rows: dict[tuple[str, str, str, str], Row],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point 6: gaps (IID over OOD classes minus OOD) with intervals, and paired gap
    differences: each FM row minus each baseline; Holm within dataset for FM primary vs B1.
    """
    gaps, comparisons = [], []
    for dataset in DATASETS:
        gap: dict[str, tuple[float, np.ndarray, bool]] = {}
        for model in (*BASELINES, *FM_ALL):
            iid, ood = rows[(dataset, "iid", "full", model)], rows[(dataset, "ood", "full", model)]
            point, reps = iid.point - ood.point, iid.reps - ood.reps
            gap[model] = (point, reps, iid.deterministic and ood.deterministic)
            gaps.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "deterministic": gap[model][2],
                    "iid_macro_f1": iid.point,
                    "ood_macro_f1": ood.point,
                    **_est("gap", hb.interval(point, reps, CONFIDENCE)),
                }
            )
        maj_iid = rows.get((dataset, "iid", "full", "majority"))
        maj_ood = rows.get((dataset, "ood", "full", "majority"))
        if maj_iid is not None and maj_ood is not None:
            gaps.append(
                {
                    "dataset": dataset,
                    "model": "majority",
                    "deterministic": True,
                    "iid_macro_f1": maj_iid.point,
                    "ood_macro_f1": maj_ood.point,
                    "gap": maj_iid.point - maj_ood.point,
                    "gap_low": np.nan,
                    "gap_high": np.nan,
                }
            )
        block = []
        for model in FM_ALL:
            for baseline in BASELINES:
                (pa, ra, _), (pb, rb, _) = gap[model], gap[baseline]
                e = hb.difference(pa - pb, ra - rb, CONFIDENCE)
                block.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "baseline": baseline,
                        "h3_test": model in FM_PRIMARY and baseline == B1,
                        **_est("gap_diff", e),
                    }
                )
        tested = [r for r in block if r["h3_test"]]
        for r, p_adj in zip(tested, hb.holm([r["gap_diff_p"] for r in tested]), strict=True):
            r["gap_diff_p_holm"] = p_adj
        comparisons.extend(block)
    return pd.DataFrame(gaps), pd.DataFrame(comparisons)


def train_counts(dataset: str) -> dict[str, int]:
    """OOD training cells per class, from the frozen split file and the training labels."""
    split = read_split(Path("data/splits") / dataset, "ood")
    backed = ad.read_h5ad(Path("data/processed") / f"{dataset}.h5ad", backed="r")
    try:
        labels = backed.obs.loc[list(split.train), "cell_type"].astype(str)
    finally:
        backed.file.close()
    return {str(k): int(v) for k, v in labels.value_counts().items()}


def per_class_table(
    rows: dict[tuple[str, str, str, str], Row], draws: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Point (v): per-class F1 difference, primary FM rows minus B1, OOD full data."""
    records = []
    for dataset in DATASETS:
        counts = train_counts(dataset)
        base = rows[(dataset, "ood", "full", B1)]
        base_point, base_reps = hb.row_class_replicates(base.runs, draws[dataset])
        classes = base.runs[0].classes
        median = float(np.median([counts[c] for c in classes]))
        for model in FM_PRIMARY:
            fm = rows[(dataset, "ood", "full", model)]
            fm_point, fm_reps = hb.row_class_replicates(fm.runs, draws[dataset])
            for j, cls in enumerate(classes):
                e = hb.interval(
                    float(fm_point[j] - base_point[j]), fm_reps[:, j] - base_reps[:, j], CONFIDENCE
                )
                outcome = "win" if e.low > 0 else "loss" if e.high < 0 else "tie"
                records.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "cell_type": cls,
                        "train_cells": counts[cls],
                        "rarity": "rare" if counts[cls] < median else "common",
                        "fm_f1": float(fm_point[j]),
                        "b1_f1": float(base_point[j]),
                        **_est("diff", e),
                        "outcome": outcome,
                    }
                )
    return pd.DataFrame(records)


def run(runs_dir: Path, out: Path, jobs: int, n_resamples: int = N_RESAMPLES) -> None:
    index = index_runs(runs_dir)
    reps = compute_replicates(index, jobs, n_resamples)
    draws = {d: hb.seed_draws(n_resamples, SEED, stream(d, "seeds")) for d in DATASETS}
    rows = build_rows(index, reps, draws)
    out.mkdir(parents=True, exist_ok=True)
    gaps, gap_comparisons = gap_tables(rows)
    tables = {
        "rows": rows_table(rows),
        "primary": primary_table(rows),
        "secondary": secondary_table(rows),
        "h1": h1_table(rows),
        "h2": h2_table(rows),
        "gaps": gaps,
        "gap_comparisons": gap_comparisons,
        "per_class": per_class_table(rows, draws),
    }
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    meta = {
        "n_resamples": n_resamples,
        "seed": SEED,
        "confidence": CONFIDENCE,
        "alpha": ALPHA,
        "runs": len(index),
        "unique_predictions": len(reps),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    logger.info("wrote %s", ", ".join(sorted(tables)))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 7 comparisons from saved predictions.")
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.runs, args.out, args.jobs, args.n_resamples)


if __name__ == "__main__":
    main()
