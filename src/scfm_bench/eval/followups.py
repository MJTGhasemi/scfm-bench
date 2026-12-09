"""Scores of the Stage 7 follow-up runs (b), (c), (d), from saved predictions.

Usage: python -m scfm_bench.eval.followups --followups results/followups --out results/analysis

Reads predictions through `eval/score.py`'s `load_run` only and uses the two-level
bootstrap of `eval/hierarchical.py` (same settings as `eval/stage7.py`; separate streams).
Writes `followup_b.parquet`, `followup_b_contrasts.parquet`, `followup_c.parquet` and
`followup_d.parquet`. These are analyses and sensitivity rows, never benchmark rows: they
are not in `results/summary.parquet`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval.score import load_run, read_record
from scfm_bench.eval.stage7 import CONFIDENCE, N_RESAMPLES, SEED
from scfm_bench.eval.summary import discover_runs

logger = logging.getLogger(__name__)

STREAMS = {"b": 101, "c": 201, "d": 301}


def _index(*dirs: Path) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for run_dir in discover_runs(d):
            r = read_record(run_dir)
            rows.append(
                {
                    "run_dir": run_dir,
                    "dataset": r.dataset,
                    "split": r.split,
                    "model": r.model,
                    "k": "full" if r.k is None else str(r.k),
                    "seed": r.seed,
                    "sha": r.predictions_sha256,
                    "n_train": r.n_train,
                }
            )
    return pd.DataFrame(rows)


def _classes(run_dir: Path) -> tuple[str, ...]:
    run = load_run(run_dir)
    counts = np.bincount(run.y_true, minlength=len(run.labels))
    return tuple(label for label, n in zip(run.labels, counts, strict=True) if n > 0)


class _Rows:
    """Two-level replicates for groups of runs on one test set."""

    def __init__(self, index: pd.DataFrame, classes: tuple[str, ...], stream: int) -> None:
        unique = index.drop_duplicates("sha")
        runs = [load_run(Path(d)) for d in unique["run_dir"]]
        reps = hb.run_replicates(runs, classes, n_resamples=N_RESAMPLES, seed=SEED, stream=stream)
        self.by_sha = dict(zip(unique["sha"], reps, strict=True))
        self.index = index
        self.draws = hb.seed_draws(N_RESAMPLES, SEED, stream + 50)

    def row(self, mask: pd.Series) -> tuple[float, np.ndarray, bool, float]:
        group = self.index[mask].sort_values("seed")
        if group.empty:
            raise KeyError("no runs for this row")
        runs = [self.by_sha[s] for s in group["sha"]]
        point, reps = hb.row_replicates(runs, self.draws)
        return point, reps, group["sha"].nunique() == 1, float(group["n_train"].mean())


def _iv(point: float, reps: np.ndarray, prefix: str = "macro_f1") -> dict[str, float]:
    e = hb.interval(point, reps, CONFIDENCE)
    return {prefix: e.estimate, f"{prefix}_low": e.low, f"{prefix}_high": e.high}


def score_b(root: Path, main_runs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = _index(root / "b" / "runs")
    main = _index(main_runs)
    out, contrasts = [], []
    for dataset in sorted(sub["dataset"].unique()):
        refs = main[
            (main.dataset == dataset)
            & (main.split == "ood")
            & (main.model == "lr")
            & main.k.isin(["100", "full"])
        ]
        refs = refs.assign(model=["lr-k100" if k == "100" else "lr-full" for k in refs.k])
        index = pd.concat([sub[sub.dataset == dataset], refs], ignore_index=True)
        rows = _Rows(index, _classes(Path(refs.iloc[0]["run_dir"])), STREAMS["b"])
        arms = {}
        for arm in sorted(index["model"].unique()):
            point, reps, det, n_train = rows.row(index["model"] == arm)
            arms[arm] = (point, reps)
            out.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "n_train": n_train,
                    "deterministic": det,
                    **_iv(point, reps),
                }
            )
        pairs = [("lr-full", "lr-k100")]
        for cap in sorted({a.split("balanced")[1] for a in arms if "balanced" in a}, key=int):
            pairs += [
                (f"lr-balanced{cap}", f"lr-random{cap}"),
                (f"lr-balanced{cap}", "lr-full"),
                (f"lr-random{cap}", "lr-full"),
            ]
        for a, b in pairs:
            pa, ra = arms[a]
            pb, rb = arms[b]
            contrasts.append(
                {"dataset": dataset, "contrast": f"{a} minus {b}", **_iv(pa - pb, ra - rb, "diff")}
            )
    return pd.DataFrame(out), pd.DataFrame(contrasts)


def score_c(root: Path, main_runs: Path) -> pd.DataFrame:
    sens = _index(root / "c" / "runs")
    main = _index(main_runs)
    main = main[(main.dataset == "d1-pancreas") & (main.model == "geneformer-knn")]
    ood_dir = Path(main[main.split == "ood"].iloc[0]["run_dir"])
    classes = _classes(ood_dir)
    out = []
    for split in ("ood", "iid"):
        index = pd.concat([sens[sens.split == split], main[main.split == split]], ignore_index=True)
        rows = _Rows(index, classes, STREAMS["c"] + (0 if split == "ood" else 1))
        for k in ("5", "10", "25", "50", "100", "full"):
            m = index.k == k
            if not (m & (index.model == "geneformer-knn-unit")).any():
                continue
            ps, rs, det, _ = rows.row(m & (index.model == "geneformer-knn-unit"))
            pm, rm, _, _ = rows.row(m & (index.model == "geneformer-knn"))
            out.append(
                {
                    "split": split,
                    "k": k,
                    "deterministic": det,
                    **_iv(ps, rs),
                    **_iv(pm, rm, "main"),
                    **_iv(ps - pm, rs - rm, "diff"),
                }
            )
    return pd.DataFrame(out)


def score_d(root: Path, analysis: Path) -> pd.DataFrame:
    sens = _index(root / "d" / "runs")
    sens["variant"] = [m.rsplit("-", 1)[1] for m in sens.model]
    sens["base_model"] = [m.rsplit("-", 1)[0] for m in sens.model]
    out = []
    for i, variant in enumerate(sorted(sens.variant.unique())):
        index = sens[sens.variant == variant].reset_index(drop=True)
        first = Path(index.iloc[0]["run_dir"])
        classes = _classes(first)
        n_test = len(load_run(first).barcodes)
        rows = _Rows(index, classes, STREAMS["d"] + i)
        b1 = rows.row(index.base_model == "lr")
        for model in ("lr", "scgpt-probe", "geneformer-probe"):
            p, r, det, _ = rows.row(index.base_model == model)
            entry = {
                "variant": variant,
                "model": model,
                "n_test": n_test,
                "n_classes": len(classes),
                "deterministic": det,
                **_iv(p, r),
            }
            if model == "lr":
                entry.update(diff=np.nan, diff_low=np.nan, diff_high=np.nan)
            else:
                entry.update(_iv(p - b1[0], r - b1[1], "diff"))
            out.append(entry)
    main_rows = pd.read_parquet(analysis / "rows.parquet")
    primary = pd.read_parquet(analysis / "primary.parquet")
    for model in ("lr", "scgpt-probe", "geneformer-probe"):
        mr = main_rows[
            (main_rows.dataset == "d3-ms")
            & (main_rows.split == "ood")
            & (main_rows.k == "full")
            & (main_rows.model == model)
        ].iloc[0]
        entry = {
            "variant": "main (as run)",
            "model": model,
            "n_test": np.nan,
            "n_classes": np.nan,
            "deterministic": bool(mr.deterministic),
            "macro_f1": mr.macro_f1,
            "macro_f1_low": mr.macro_f1_low,
            "macro_f1_high": mr.macro_f1_high,
        }
        prim = primary[
            (primary.dataset == "d3-ms") & (primary.k == "full") & (primary.model == model)
        ]
        if prim.empty:
            entry.update(diff=np.nan, diff_low=np.nan, diff_high=np.nan)
        else:
            q = prim.iloc[0]
            entry.update(diff=q["diff"], diff_low=q.diff_low, diff_high=q.diff_high)
        out.append(entry)
    frame = pd.DataFrame(out)
    summary = pd.read_parquet(Path("results/summary.parquet"))
    main_test = summary[
        (summary.dataset == "d3-ms") & (summary.split == "ood") & (summary.scope == "test")
    ].iloc[0]
    frame.loc[frame.variant == "main (as run)", "n_test"] = main_test.n_cells
    frame.loc[frame.variant == "main (as run)", "n_classes"] = main_test.n_classes
    return frame


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the Stage 7 follow-up runs.")
    parser.add_argument("--followups", type=Path, default=Path("results/followups"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    b, b_contrasts = score_b(args.followups, args.runs)
    b.to_parquet(args.out / "followup_b.parquet", index=False)
    b_contrasts.to_parquet(args.out / "followup_b_contrasts.parquet", index=False)
    score_c(args.followups, args.runs).to_parquet(args.out / "followup_c.parquet", index=False)
    score_d(args.followups, args.out).to_parquet(args.out / "followup_d.parquet", index=False)
    logger.info("wrote the follow-up tables to %s", args.out)


if __name__ == "__main__":
    main()
