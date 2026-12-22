"""Verdicts on E1, E2 and E3 from the Stage 9 tables (rules: docs/PLAN_STAGE9.md, section 7).

Reads only the tables of `eval/stage9_tables.py` (no labels, no predictions). The rules
were fixed on 2026-12-19, before any Stage 9 data, run or result:

  - E1 (primary): on D1-donor at full data, the shift contrast C is below zero (Holm over
    the four probes) for at least three of the four probes, with the same sign in all four
    held-out donors for each probe counted.
  - E2 (secondary, supporting): the same on D4, between its `tech` and `donor` groups,
    without a donor requirement (D4's donor group is one sample).
  - E3: with the Stage 7 primary rule on the two new probes (12 tests per test set, Holm),
    neither is "FM better" than B1 at full data on the two technology-shift test sets
    (v1.0 D1 OOD, D4 `tech`), and both are "FM better" at full data on D3 under cell-level
    and donor-level intervals.
  - Any statement about the kind of shift rests on E1 (`claim`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from scfm_bench.eval import stage9_tables as t9

CLAIMS = {
    (True, True): (
        "E1 holds and E2 holds: the claim about the kind of shift is made for pancreas and "
        "is described as supported in blood."
    ),
    (True, False): (
        "E1 holds and E2 does not: the claim about the kind of shift is made for pancreas "
        "only, and the supporting test did not agree."
    ),
    (False, True): (
        "E1 does not hold: no claim about the kind of shift is made. The E2 result is an "
        "observation on D4, with its two limitations (per-library labels, one donor sample)."
    ),
    (False, False): (
        "E1 does not hold: no claim about the kind of shift is made. E2 does not hold either."
    ),
}


@dataclass(frozen=True)
class Verdict:
    """`holds` is the plan's rule applied to `table`; `detail` holds the counts behind it."""

    name: str
    holds: bool
    table: pd.DataFrame
    detail: dict[str, Any]


def _contrast_verdict(contrast: pd.DataFrame, family: str, name: str) -> Verdict:
    rows = contrast[(contrast["family"] == family) & (contrast["role"] == "confirmatory")]
    rows = rows.reset_index(drop=True)
    if sorted(rows["model"]) != sorted(t9.PROBES) or set(rows["k"]) != {t9.FULL}:
        raise ValueError(f"{name}: expected one full-data row per probe, found {len(rows)} rows")
    counted = int(rows["counted"].sum())
    detail = {
        "probes": len(rows),
        "counted": counted,
        "needed": t9.MIN_COUNTED,
        "below_zero": int((rows["contrast"] < 0).sum()),
        "significant_below_zero": int(
            ((rows["contrast"] < 0) & (rows["contrast_p_holm"] <= t9.ALPHA)).sum()
        ),
    }
    return Verdict(name, counted >= t9.MIN_COUNTED, rows, detail)


def e1(contrast: pd.DataFrame) -> Verdict:
    """E1: at least three of the four probes counted on D1-donor."""
    return _contrast_verdict(contrast, t9.FAMILY_D1, "E1")


def e2(contrast: pd.DataFrame) -> Verdict:
    """E2: at least three of the four probes counted on D4."""
    return _contrast_verdict(contrast, t9.FAMILY_D4, "E2")


def e3(new_models: pd.DataFrame) -> Verdict:
    """E3: both parts must hold (see the module docstring)."""
    full = new_models[new_models["k"] == t9.FULL]
    tech_views = (t9.v1_view("d1-pancreas"), t9.D4_TECH)
    tech = full[full["view"].isin(tech_views)]
    d3 = full[full["view"] == t9.v1_view(t9.D3)]
    for part, expected in ((tech, 2 * len(t9.NEW_PROBES)), (d3, len(t9.NEW_PROBES))):
        if len(part) != expected:
            raise ValueError(f"E3: expected {expected} full-data rows, found {len(part)}")
    tech_fm_better = int((tech["decision_cells"] == t9.FM_BETTER).sum())
    d3_cells = d3["decision_cells"] == t9.FM_BETTER
    d3_donors = d3["donor_decision"] == t9.FM_BETTER
    technology_side = tech_fm_better == 0
    d3_side = bool((d3_cells & d3_donors).all())
    detail = {
        "technology_side_holds": technology_side,
        "technology_side_fm_better": tech_fm_better,
        "technology_side_tests": len(tech),
        "d3_side_holds": d3_side,
        "d3_fm_better_cells": int(d3_cells.sum()),
        "d3_fm_better_donors": int(d3_donors.sum()),
        "d3_tests": len(d3),
    }
    table = pd.concat([tech, d3]).reset_index(drop=True)
    return Verdict("E3", technology_side and d3_side, table, detail)


def claim(e1_holds: bool, e2_holds: bool) -> str:
    """What the write-up may say about the kind of shift (plan, "Where the claim rests")."""
    return CLAIMS[(e1_holds, e2_holds)]


def verdicts(contrast: pd.DataFrame, new_models: pd.DataFrame) -> dict[str, Any]:
    """E1 to E3 and the claim, as a JSON-ready mapping."""
    v1, v2, v3 = e1(contrast), e2(contrast), e3(new_models)
    return {
        "E1": {"holds": v1.holds, **v1.detail},
        "E2": {"holds": v2.holds, **v2.detail},
        "E3": {"holds": v3.holds, **v3.detail},
        "claim": claim(v1.holds, v2.holds),
    }
