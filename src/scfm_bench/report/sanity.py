"""The Stage 4 sanity checks, computed from the summary table.

Usage: python -m scfm_bench.report.sanity --summary results/summary.parquet
Exits with status 1 if a check fails.

  1. Every baseline beats the majority class (B0): each run's macro-F1 on the whole test
     set is above B0's on the same dataset and split. B0 runs on full data only, so
     few-shot runs are compared with the full-data B0.
     On a split with several named test groups (Stage 9) the same holds within each
     test group, against B0's score on that group.
  2. IID is not below OOD by more than noise: the robustness gap's interval must not lie
     entirely below zero. This check does not apply to B0, whose gap only reflects how
     the share of its one predicted class differs between the two test sets.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.eval.summary import (
    SCOPE_OOD_CLASSES,
    SCOPE_TEST,
    SCOPE_TEST_GROUP,
    read_summary,
)

MAJORITY = "majority"
DECIMALS = 4
PASS, FAIL = "pass", "FAIL"


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


def beats_majority(summary: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, split, k and model: how many runs score above B0, and the lowest score.

    A group with no B0 run on its dataset and split fails.
    """
    rows = summary[summary["scope"] == SCOPE_TEST]
    b0 = rows[(rows["model"] == MAJORITY) & rows["k"].isna()]
    floor = b0.groupby(["dataset", "split"])["macro_f1"].max()
    others = rows[rows["model"] != MAJORITY]
    records = []
    keyed = others.assign(k=["full" if pd.isna(k) else str(int(k)) for k in others["k"]])
    for (dataset, split, model, k), group in keyed.groupby(
        ["dataset", "split", "model", "k"], sort=True
    ):
        reference = floor.get((dataset, split))
        above = 0 if reference is None else int((group["macro_f1"] > reference).sum())
        records.append(
            {
                "dataset": dataset,
                "split": split,
                "model": model,
                "k": k,
                "runs": len(group),
                "runs above B0": above,
                "B0 macro-F1": float("nan") if reference is None else round(reference, DECIMALS),
                "lowest macro-F1": round(float(group["macro_f1"].min()), DECIMALS),
                "check": _verdict(above == len(group)),
            }
        )
    return pd.DataFrame.from_records(records)


def beats_majority_by_test_group(summary: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, test group, k and model: how many runs score above B0 on that group.

    Covers the splits with several named test groups; empty when the summary has none.
    A group with no B0 run on its dataset fails.
    """
    rows = summary[summary["scope"] == SCOPE_TEST_GROUP]
    b0 = rows[(rows["model"] == MAJORITY) & rows["k"].isna()]
    floor = b0.groupby(["dataset", "group"])["macro_f1"].max()
    others = rows[rows["model"] != MAJORITY]
    records = []
    keyed = others.assign(k=["full" if pd.isna(k) else str(int(k)) for k in others["k"]])
    for (dataset, group, model, k), runs in keyed.groupby(
        ["dataset", "group", "model", "k"], sort=True
    ):
        reference = floor.get((dataset, group))
        above = 0 if reference is None else int((runs["macro_f1"] > reference).sum())
        records.append(
            {
                "dataset": dataset,
                "test group": group,
                "model": model,
                "k": k,
                "runs": len(runs),
                "runs above B0": above,
                "B0 macro-F1": float("nan") if reference is None else round(reference, DECIMALS),
                "lowest macro-F1": round(float(runs["macro_f1"].min()), DECIMALS),
                "check": _verdict(above == len(runs)),
            }
        )
    return pd.DataFrame.from_records(records)


def iid_not_below_ood(summary: pd.DataFrame) -> pd.DataFrame:
    """Per dataset and model (B0 excluded): the robustness gaps and whether any is below noise.

    A run pair fails when the upper end of its gap interval is below zero.
    """
    rows = summary[
        (summary["scope"] == SCOPE_OOD_CLASSES)
        & summary["gap"].notna()
        & (summary["model"] != MAJORITY)
    ]
    records = []
    for (dataset, model), group in rows.groupby(["dataset", "model"], sort=True):
        below = int((group["gap_ci_high"] < 0).sum())
        records.append(
            {
                "dataset": dataset,
                "model": model,
                "run pairs": len(group),
                "lowest gap": round(float(group["gap"].min()), DECIMALS),
                "lowest gap CI upper end": round(float(group["gap_ci_high"].min()), DECIMALS),
                "pairs below noise": below,
                "check": _verdict(below == 0),
            }
        )
    return pd.DataFrame.from_records(records)


def failures(summary: pd.DataFrame) -> list[str]:
    """One line per failed check group; empty when every check passes."""
    lines = []
    for name, table in (
        ("beats majority", beats_majority(summary)),
        ("IID not below OOD", iid_not_below_ood(summary)),
    ):
        if table.empty:
            lines.append(f"{name}: no rows to check")
            continue
        for row in table[table["check"] == FAIL].to_dict("records"):
            lines.append(f"{name}: {row}")
    by_group = beats_majority_by_test_group(summary)
    if not by_group.empty:
        for row in by_group[by_group["check"] == FAIL].to_dict("records"):
            lines.append(f"beats majority within a test group: {row}")
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the baseline sanity checks.")
    parser.add_argument("--summary", type=Path, required=True, help="results/summary.parquet")
    args = parser.parse_args(argv)
    found = failures(read_summary(args.summary))
    for line in found:
        sys.stderr.write(f"SANITY FAIL {line}\n")
    if found:
        sys.exit(1)
    sys.stdout.write("sanity checks passed\n")


if __name__ == "__main__":
    main()
