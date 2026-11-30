"""Tables generated from `results/summary.parquet`. Every reported number comes from here.

Usage: python -m scfm_bench.report.tables --summary results/summary.parquet
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.eval.summary import SCOPE_GROUP, SCOPE_OOD_CLASSES, SCOPE_TEST, read_summary

RUN_KEYS = ["dataset", "model", "regime", "seed"]
DECIMALS = 4


def _k_labels(k: pd.Series) -> list[str]:
    return ["full" if pd.isna(value) else str(int(value)) for value in k]


def _with_interval(frame: pd.DataFrame) -> pd.Series:
    return frame.apply(
        lambda r: (
            f"{r['macro_f1']:.{DECIMALS}f} "
            f"[{r['macro_f1_ci_low']:.{DECIMALS}f}, {r['macro_f1_ci_high']:.{DECIMALS}f}]"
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


def scores_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per run: the headline scores on the whole test set."""
    rows = summary[summary["scope"] == SCOPE_TEST].reset_index(drop=True)
    head = pd.DataFrame(
        {
            "dataset": rows["dataset"],
            "split": rows["split"],
            "model": rows["model"],
            "regime": rows["regime"],
            "k": _k_labels(rows["k"]),
            "seed": rows["seed"],
        }
    )
    table = pd.concat([head, _score_columns(rows)], axis=1)
    return table.sort_values(["dataset", "model", "regime", "k", "seed", "split"]).reset_index(
        drop=True
    )


def group_table(summary: pd.DataFrame) -> pd.DataFrame:
    """One row per run and group (D1: technology): the secondary scores."""
    rows = summary[summary["scope"] == SCOPE_GROUP].reset_index(drop=True)
    head = pd.DataFrame(
        {
            "dataset": rows["dataset"],
            "split": rows["split"],
            "model": rows["model"],
            "k": _k_labels(rows["k"]),
            "seed": rows["seed"],
            "group": rows["group"],
        }
    )
    return pd.concat([head, _score_columns(rows)], axis=1)


def robustness_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """IID minus OOD macro-F1 per full-data run pair, on matching classes.

    The IID macro-F1 is the `ood_classes` row: averaged over the classes scored in the
    dataset's OOD test set. `classes` is the number of classes both sides average over.

    Raises:
        ValueError: if a pair's two sides average over different class sets, or a key
            matches more than one run.
    """
    full = summary[summary["k"].isna()]
    iid = full[(full["split"] == "iid") & (full["scope"] == SCOPE_OOD_CLASSES)]
    ood = full[(full["split"] == "ood") & (full["scope"] == SCOPE_TEST)]
    pairs = iid.merge(ood, on=RUN_KEYS, suffixes=("_iid", "_ood"), validate="one_to_one")
    mismatched = pairs[
        pairs.apply(lambda r: list(r["classes_iid"]) != list(r["classes_ood"]), axis=1)
    ]
    if len(mismatched):
        raise ValueError(
            "IID and OOD sides average over different classes for "
            f"{mismatched[RUN_KEYS].to_dict('records')}"
        )
    table = pd.DataFrame(
        {
            "dataset": pairs["dataset"],
            "model": pairs["model"],
            "regime": pairs["regime"],
            "seed": pairs["seed"],
            "classes": pairs["n_classes_ood"],
            "IID macro-F1": pairs["macro_f1_iid"].round(DECIMALS),
            "OOD macro-F1": pairs["macro_f1_ood"].round(DECIMALS),
            "gap (IID - OOD)": (pairs["macro_f1_iid"] - pairs["macro_f1_ood"]).round(DECIMALS),
        }
    )
    return table.sort_values(RUN_KEYS).reset_index(drop=True)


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
        cells = [f"{v:.{DECIMALS}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(summary: pd.DataFrame) -> str:
    sections = [
        ("Scores on the whole test set", scores_table(summary)),
        ("Robustness gap on matching classes (full training data)", robustness_gap(summary)),
        ("Scores per group", group_table(summary)),
    ]
    return "\n\n".join(f"## {title}\n\n{to_markdown(table)}" for title, table in sections) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the result tables as markdown.")
    parser.add_argument("--summary", type=Path, required=True, help="results/summary.parquet")
    args = parser.parse_args(argv)
    sys.stdout.write(render(read_summary(args.summary)))


if __name__ == "__main__":
    main()
