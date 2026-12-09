"""Verdicts on H1, H2 and H3 from the Stage 7 tables (rules: docs/DECISIONS.md, Stage 7).

Reads only `results/analysis/*.parquet` (no labels). Each function returns a per-dataset
(or per model and dataset) table with the outcome, and an overall verdict string.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

H1_MARGIN = 0.02
ALPHA = 0.05
FEW_SHOT_KS = ("5", "10", "25")


@dataclass(frozen=True)
class Verdict:
    table: pd.DataFrame
    overall: str
    counts: dict[str, int]


def h1(h1_rows: pd.DataFrame) -> Verdict:
    """H1 holds on a dataset if, for every comparator, the upper bound of (FM - B1) <= 0.02."""
    rows = h1_rows.copy()
    rows["b1_not_more_than_2_behind"] = rows["diff_high"] <= H1_MARGIN
    rows["literal_within_2"] = (rows["diff_low"] >= -H1_MARGIN) & (rows["diff_high"] <= H1_MARGIN)
    rows["b1_ahead_by_more_than_2"] = rows["diff_high"] < -H1_MARGIN
    per_dataset = (
        rows.groupby("dataset", sort=False)
        .agg(
            holds=("b1_not_more_than_2_behind", "all"),
            literal_within_2=("literal_within_2", "all"),
            b1_ahead_by_more_than_2=("b1_ahead_by_more_than_2", "any"),
        )
        .reset_index()
    )
    n = int(per_dataset["holds"].sum())
    overall = "holds" if n >= 2 else "does not hold"
    return Verdict(
        rows.merge(per_dataset[["dataset", "holds"]], on="dataset"),
        overall,
        {"datasets_holding": n, "datasets": len(per_dataset)},
    )


def h2(h2_rows: pd.DataFrame, primary: pd.DataFrame) -> Verdict:
    """Per (FM, dataset): supported, contradicted or not shown (rule in DECISIONS)."""
    rows = h2_rows.copy()
    better = primary[primary["decision"] == "FM better"]
    outcomes = []
    for _, r in rows.iterrows():
        fm_better = better[(better["dataset"] == r["dataset"]) & (better["model"] == r["model"])]
        any_better = not fm_better.empty
        top_better = r["k_largest_advantage"] in set(fm_better["k"])
        if r["contrast_low"] > 0 and r["k_largest_advantage"] in FEW_SHOT_KS and top_better:
            outcomes.append("supported")
        elif r["contrast_high"] < 0 or not any_better:
            outcomes.append("contradicted")
        else:
            outcomes.append("not shown")
    rows["outcome"] = outcomes
    counts = {
        k: int((rows["outcome"] == k).sum()) for k in ("supported", "contradicted", "not shown")
    }
    half = len(rows) / 2
    if counts["supported"] > half:
        overall = "holds"
    elif counts["contradicted"] > half:
        overall = "does not hold"
    else:
        overall = "mixed"
    return Verdict(rows, overall, {**counts, "pairs": len(rows)})


def h3(gap_comparisons: pd.DataFrame) -> Verdict:
    """Contradicted on a dataset if a primary FM gap is smaller than B1's at Holm p <= 0.05."""
    tested = gap_comparisons[gap_comparisons["h3_test"]].copy()
    tested["fm_gap_smaller"] = (tested["gap_diff"] < 0) & (tested["gap_diff_p_holm"] <= ALPHA)
    tested["fm_gap_larger"] = (tested["gap_diff"] > 0) & (tested["gap_diff_p_holm"] <= ALPHA)
    per_dataset = tested.groupby("dataset", sort=False)["fm_gap_smaller"].any()
    n = int(per_dataset.sum())
    if n == 0:
        overall = "holds"
    elif n >= 2:
        overall = "does not hold"
    else:
        overall = "mixed"
    return Verdict(tested, overall, {"datasets_contradicted": n, "datasets": len(per_dataset)})
