"""Tables generated from `results/summary.parquet`. Every reported number comes from here.

Usage: python -m scfm_bench.report.tables --summary results/summary.parquet [--per-run]

The default output aggregates over seeds: the mean and the standard deviation over seeds.
The interval of a seed mean is the two-level bootstrap of Stage 7 (seeds and test cells,
`eval/stage7.py`), read from `results/analysis/` when it exists; it replaced the mean of
the per-seed interval bounds, which is not an interval of the mean (docs/DECISIONS.md,
Stage 7). Rows without such an interval (per-group rows) show none. Timings are marked
"contended" when the runs were made several at a time. A model that learned from
unlabelled cells in a run is marked semi-supervised in every table, and a foundation
model whose pretraining corpus contains the dataset's source studies is marked too
(`report/overlap.py`).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.eval.summary import SCOPE_GROUP, SCOPE_OOD_CLASSES, SCOPE_TEST, read_summary
from scfm_bench.report import overlap, sanity

RUN_KEYS = ["dataset", "model", "regime", "seed"]
DECIMALS = 4
FULL = "full"
SEMI_SUPERVISED = "semi-supervised"
# Timings of runs made several at a time include competition for cores.
CONTENDED = "contended"
SEQUENTIAL = "sequential"


def _k_labels(k: pd.Series) -> list[str]:
    return [FULL if pd.isna(value) else str(int(value)) for value in k]


def _k_order(label: str) -> int:
    return sys.maxsize if label == FULL else int(label)


def _model_labels(rows: pd.DataFrame) -> list[str]:
    """The model name, marked when the run learned from unlabelled cells or carries a note."""
    labels = []
    for model, n_unlabelled, note in zip(
        rows["model"], rows["n_unlabelled"], rows["note"], strict=True
    ):
        marks = ([SEMI_SUPERVISED] if n_unlabelled > 0 else []) + ([] if pd.isna(note) else [note])
        labels.append(f"{model} ({'; '.join(marks)})" if marks else str(model))
    return labels


def _labelled(rows: pd.DataFrame) -> pd.DataFrame:
    """A copy with the display columns `k` (as a label) and `model` (with its marking)."""
    out = rows.reset_index(drop=True).copy()
    out["k"] = _k_labels(out["k"])
    out["model"] = _model_labels(out)
    return out


def _interval(low: float, high: float) -> str:
    return f"[{low:.{DECIMALS}f}, {high:.{DECIMALS}f}]"


def _with_interval(frame: pd.DataFrame) -> pd.Series:
    return frame.apply(
        lambda r: (
            f"{r['macro_f1']:.{DECIMALS}f} "
            + _interval(r["macro_f1_ci_low"], r["macro_f1_ci_high"])
        ),
        axis=1,
    )


def _score_columns(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cells": rows["n_cells"],
            "classes": rows["n_classes"],
            "macro-F1 [95% CI]": _with_interval(rows),
            "accuracy": rows["accuracy"].round(DECIMALS),
            "balanced accuracy": rows["balanced_accuracy"].round(DECIMALS),
            "ECE": rows["ece"].round(DECIMALS),
        }
    )


def _sorted(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sort by `by`, with `k` in numeric order and full data last."""
    return table.sort_values(
        by, key=lambda column: column.map(_k_order) if column.name == "k" else column
    ).reset_index(drop=True)


def scores_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per run: the headline scores on the whole test set."""
    rows = _labelled(summary[summary["scope"] == SCOPE_TEST])
    head = rows[["dataset", "split", "model", "regime", "k", "seed"]]
    table = pd.concat([head, _score_columns(rows)], axis=1)
    return overlap.flag(_sorted(table, ["dataset", "model", "regime", "k", "seed", "split"]))


def _aggregate(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and spread over seeds of the scores of `rows`, one row per `keys`."""
    if rows.empty:
        return pd.DataFrame()
    grouped = rows.groupby(keys, sort=False)
    table = grouped.agg(
        seeds=("seed", "nunique"),
        runs=("seed", "size"),
        mean=("macro_f1", "mean"),
        std=("macro_f1", "std"),
        accuracy=("accuracy", "mean"),
        balanced=("balanced_accuracy", "mean"),
        ece=("ece", "mean"),
        fit_s=("fit_s", "mean"),
        total_s=("total_s", "mean"),
        jobs=("concurrent_jobs", "max"),
    ).reset_index()
    if (table["seeds"] != table["runs"]).any():
        raise ValueError(f"a seed has more than one run for the same {keys}")
    return pd.DataFrame(
        {
            **{key: table[key] for key in keys},
            "seeds": table["seeds"],
            "macro-F1 mean": table["mean"].round(DECIMALS),
            "std over seeds": table["std"].round(DECIMALS),
            "accuracy": table["accuracy"].round(DECIMALS),
            "balanced accuracy": table["balanced"].round(DECIMALS),
            "ECE": table["ece"].round(DECIMALS),
            "fit s / run": table["fit_s"].round(1),
            "total s / run": table["total_s"].round(1),
            "timing": [CONTENDED if jobs > 1 else SEQUENTIAL for jobs in table["jobs"]],
        }
    )


SEED_MEAN_CI = "95% CI of the seed mean (seeds and cells)"


def _with_seed_mean_interval(
    table: pd.DataFrame, raw_models: pd.Series, intervals: pd.DataFrame | None, keys: list[str]
) -> pd.DataFrame:
    """`table` with the two-level interval of each row's seed mean, when `intervals` is given."""
    if intervals is None or table.empty:
        return table
    out = table.copy()
    out["_model"] = raw_models.to_numpy()
    merged = out.merge(
        intervals.rename(columns={"model": "_model"}), on=[*keys, "_model"], how="left"
    )
    position = list(out.columns).index("std over seeds") + 1
    values = [
        "-" if pd.isna(lo) else _interval(lo, hi) + (" (cells only)" if det else "")
        for lo, hi, det in zip(merged["low"], merged["high"], merged["deterministic"], strict=True)
    ]
    out.insert(position, SEED_MEAN_CI, values)
    return out.drop(columns="_model")


def results_table(summary: pd.DataFrame, intervals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per dataset, split, training budget and model: scores on the whole test set, over seeds.

    `intervals` (`results/analysis/rows.parquet`) adds the two-level interval of each seed
    mean; IID rows have none there (their Stage 7 interval is over the OOD classes).

    Raises:
        ValueError: if a seed has two runs of the same dataset, split, k and model.
    """
    raw = summary[summary["scope"] == SCOPE_TEST].reset_index(drop=True)
    rows = _labelled(raw)
    rows["_model"] = raw["model"].to_numpy()
    table = _aggregate(rows, ["dataset", "split", "k", "model", "_model"])
    if not table.empty:
        ivals = None
        if intervals is not None:
            ivals = intervals[intervals["split"] == "ood"].rename(
                columns={"macro_f1_low": "low", "macro_f1_high": "high"}
            )[["dataset", "split", "k", "model", "low", "high", "deterministic"]]
        models = table.pop("_model")
        table = _with_seed_mean_interval(table, models, ivals, ["dataset", "split", "k"])
    return (
        table if table.empty else overlap.flag(_sorted(table, ["dataset", "split", "k", "model"]))
    )


def label_efficiency_table(summary: pd.DataFrame) -> pd.DataFrame:
    """OOD macro-F1 (mean ± std over seeds) per model, one column per training budget k."""
    rows = summary[(summary["scope"] == SCOPE_TEST) & (summary["split"] == "ood")]
    if rows.empty:
        return pd.DataFrame()
    rows = rows.reset_index(drop=True).copy()
    # One row per model: mark it if any of its few-shot runs was semi-supervised or noted.
    semi = set(rows.loc[rows["n_unlabelled"] > 0, "model"])
    notes = {
        (dataset, model): note
        for dataset, model, note in zip(rows["dataset"], rows["model"], rows["note"], strict=True)
        if not pd.isna(note)
    }
    labels = []
    for dataset, model in zip(rows["dataset"], rows["model"], strict=True):
        marks = [SEMI_SUPERVISED] if model in semi else []
        marks += [notes[(dataset, model)]] if (dataset, model) in notes else []
        labels.append(f"{model} ({'; '.join(marks)} at k < full)" if marks else model)
    rows["model"] = labels
    rows["k"] = _k_labels(rows["k"])
    stats = rows.groupby(["dataset", "model", "k"])["macro_f1"].agg(["mean", "std", "count"])
    cells = stats.apply(
        lambda r: (
            f"{r['mean']:.{DECIMALS}f}"
            + (f" ± {r['std']:.{DECIMALS}f}" if r["count"] > 1 else "")
            + f" (n={int(r['count'])})"
        ),
        axis=1,
    )
    wide = cells.unstack("k")
    budgets: list[str] = sorted([str(c) for c in wide.columns], key=_k_order)
    wide = wide[budgets].fillna("-")
    wide.columns = [f"k={k}" for k in wide.columns]
    return overlap.flag(wide.reset_index())


def group_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per run and group (D1: technology): the secondary scores."""
    rows = _labelled(summary[summary["scope"] == SCOPE_GROUP])
    head = rows[["dataset", "split", "model", "k", "seed", "group"]]
    return overlap.flag(pd.concat([head, _score_columns(rows)], axis=1))


def group_results_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Per group (D1: technology), training budget and model: scores over seeds."""
    rows = _labelled(summary[summary["scope"] == SCOPE_GROUP])
    table = _aggregate(rows, ["dataset", "group", "k", "model"])
    if table.empty:
        return table
    table = table.drop(columns=["fit s / run", "total s / run", "timing"])
    return overlap.flag(_sorted(table, ["dataset", "group", "k", "model"]))


def _gap_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """IID rows that hold a robustness gap, with the OOD run's row joined on.

    Raises:
        ValueError: if a pair's two sides average over different class sets.
    """
    iid = summary[(summary["scope"] == SCOPE_OOD_CLASSES) & summary["gap"].notna()]
    ood = summary[summary["scope"] == SCOPE_TEST]
    pairs = iid.merge(
        ood[["run_id", "macro_f1", "classes"]].rename(columns={"run_id": "gap_ood_run_id"}),
        on="gap_ood_run_id",
        suffixes=("_iid", "_ood"),
        validate="one_to_one",
    )
    mismatched = pairs[
        pairs.apply(lambda r: list(r["classes_iid"]) != list(r["classes_ood"]), axis=1)
    ]
    if len(mismatched):
        raise ValueError(
            "IID and OOD sides average over different classes for "
            f"{mismatched[RUN_KEYS].to_dict('records')}"
        )
    return pairs.sort_values(RUN_KEYS).reset_index(drop=True)


def robustness_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """IID minus OOD macro-F1 per full-data run pair, on matching classes, with its interval.

    The IID macro-F1 is the `ood_classes` row: averaged over the classes scored in the
    dataset's OOD test set. The interval resamples the two test sets independently.

    Raises:
        ValueError: if a pair's two sides average over different class sets.
    """
    pairs = _gap_rows(summary)
    table = pd.DataFrame(
        {
            "dataset": pairs["dataset"],
            "model": pairs["model"],
            "regime": pairs["regime"],
            "seed": pairs["seed"],
            "classes": pairs["n_classes"],
            "IID macro-F1": pairs["macro_f1_iid"].round(DECIMALS),
            "OOD macro-F1": pairs["macro_f1_ood"].round(DECIMALS),
            "gap (IID - OOD)": pairs["gap"].round(DECIMALS),
            "gap 95% CI": [
                _interval(lo, hi)
                for lo, hi in zip(pairs["gap_ci_low"], pairs["gap_ci_high"], strict=True)
            ],
        }
    )
    return overlap.flag(table)


def robustness_gap_results(summary: pd.DataFrame, gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """The robustness gap per dataset and model, over seeds.

    `gaps` (`results/analysis/gaps.parquet`) adds the two-level interval of the mean gap.
    """
    pairs = _gap_rows(summary)
    if pairs.empty:
        return pd.DataFrame()
    table = (
        pairs.groupby(["dataset", "model"], sort=True)
        .agg(
            seeds=("seed", "nunique"),
            classes=("n_classes", "first"),
            iid=("macro_f1_iid", "mean"),
            ood=("macro_f1_ood", "mean"),
            gap=("gap", "mean"),
            std=("gap", "std"),
        )
        .reset_index()
    )
    out = pd.DataFrame(
        {
            "dataset": table["dataset"],
            "model": table["model"],
            "seeds": table["seeds"],
            "classes": table["classes"],
            "IID macro-F1 mean": table["iid"].round(DECIMALS),
            "OOD macro-F1 mean": table["ood"].round(DECIMALS),
            "gap mean": table["gap"].round(DECIMALS),
            "gap std over seeds": table["std"].round(DECIMALS),
        }
    )
    if gaps is not None:
        merged = out[["dataset", "model"]].merge(gaps, on=["dataset", "model"], how="left")
        out["95% CI of the mean gap (seeds and cells)"] = [
            "-" if pd.isna(lo) else _interval(lo, hi) + (" (cells only)" if det else "")
            for lo, hi, det in zip(
                merged["gap_low"], merged["gap_high"], merged["deterministic"], strict=True
            )
        ]
    return overlap.flag(out)


def to_markdown(table: pd.DataFrame) -> str:
    """Render a table as GitHub-flavoured markdown; numbers are right-aligned."""
    if table.empty:
        return "(no rows)"
    numeric = [pd.api.types.is_numeric_dtype(table[c]) for c in table.columns]
    lines = [
        "| " + " | ".join(str(c) for c in table.columns) + " |",
        "|" + "|".join("---:" if n else "---" for n in numeric) + "|",
    ]
    for row in table.itertuples(index=False):
        cells = [_cell(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _cell(value: object) -> str:
    if isinstance(value, float):
        return "-" if pd.isna(value) else f"{value:.{DECIMALS}f}"
    return str(value)


def render(summary: pd.DataFrame, *, per_run: bool = False, analysis: Path | None = None) -> str:
    """Every table as markdown: aggregated over seeds, or one row per run with `per_run`.

    With `analysis` (a directory holding Stage 7's `rows.parquet` and `gaps.parquet`), the
    aggregated tables carry the two-level intervals of the seed means.
    """
    intervals = gaps = None
    if analysis is not None and (analysis / "rows.parquet").is_file():
        intervals = pd.read_parquet(analysis / "rows.parquet")
        gaps = pd.read_parquet(analysis / "gaps.parquet")
    if per_run:
        sections = [
            ("Scores on the whole test set, per run", scores_table(summary)),
            ("Robustness gap on matching classes, per run", robustness_gap(summary)),
            ("Scores per group, per run", group_table(summary)),
        ]
    else:
        sections = [
            ("Results on the whole test set, over seeds", results_table(summary, intervals)),
            (
                "Label efficiency: OOD macro-F1 by labelled cells per class",
                label_efficiency_table(summary),
            ),
            (
                "Robustness gap on matching classes (full training data)",
                robustness_gap_results(summary, gaps),
            ),
            ("Results per group, over seeds", group_results_table(summary)),
            (
                "Sanity check: every baseline beats the majority class",
                sanity.beats_majority(summary),
            ),
            (
                "Sanity check: IID is not below OOD by more than noise",
                sanity.iid_not_below_ood(summary),
            ),
        ]
    return (
        "\n\n".join(
            f"## {title}\n\n{to_markdown(overlap.flag(table))}" for title, table in sections
        )
        + "\n"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the result tables as markdown.")
    parser.add_argument("--summary", type=Path, required=True, help="results/summary.parquet")
    parser.add_argument("--per-run", action="store_true", help="one row per run, not per model")
    parser.add_argument(
        "--analysis", type=Path, default=Path("results/analysis"), help="Stage 7 tables"
    )
    args = parser.parse_args(argv)
    sys.stdout.write(
        render(read_summary(args.summary), per_run=args.per_run, analysis=args.analysis)
    )


if __name__ == "__main__":
    main()
