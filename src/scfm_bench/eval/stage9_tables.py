"""The Stage 9 comparisons, from row replicates (docs/PLAN_STAGE9.md, sections 4, 7, 8).

Pure functions: they take the rows of `eval/stage9.py` (seed mean and two-level bootstrap
replicates of macro-F1 per view, model and budget) and return the tables. No file is read
here and no label is seen. Rules, all fixed in the plan before any Stage 9 run:

  - Decisions are those of Stage 7: 95% percentile intervals, p-values by inverting the
    interval, Holm at 0.05 within a family, "FM better", "B1 better" or "no difference
    shown".
  - Shift contrast C(M, k) = [M minus B1 on the technology group] minus [M minus B1 on the
    donor group]. The two groups' cells are resampled independently (each view has its own
    stream) and seeds are paired (one seed draw per family).
  - D1-donor: every comparison is also computed per held-out donor (per fold), and a
    confirmatory decision additionally requires the same sign in all four.
  - D3: the donor-level decision is the reported one.
  - Technology groups: an interval that resamples whole technologies stands next to the
    main one. No decision uses it.
  - Exploratory rows (fine-tuned scGPT, the coarse-label sensitivity) get intervals and no
    p-value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from scfm_bench.eval import hierarchical as hb

FloatArray = npt.NDArray[np.float64]

CONFIDENCE = 0.95
ALPHA = 0.05
FOLDS = (1, 2, 3, 4)
KS = ("5", "10", "25", "50", "100", "full")
FULL = "full"
B1 = "lr"
B0 = "majority"
BASELINES = ("lr", "pca-knn", "mlp", "lightgbm", "scvi-lr")
PROBES = ("scgpt-probe", "geneformer-probe", "uce-probe", "tf-probe")
NEW_PROBES = ("uce-probe", "tf-probe")
KNN = ("scgpt-knn", "geneformer-knn", "uce-knn", "tf-knn")
NEW_KNN = ("uce-knn", "tf-knn")
FT = "scgpt-ft"

FAMILY_D1 = "d1-donor"
FAMILY_D4 = "d4-pbmc"
V1_DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
D3 = "d3-ms"

D1_DONOR = "d1-donor/donor"
D1_TECH = "d1-donor/tech"
D1_TECH_UNITS = "d1-donor/tech@technology"
D4_TECH = "d4-pbmc/tech"
D4_DONOR = "d4-pbmc/donor"
D4_BOTH = "d4-pbmc/both"
D4_TECH_UNITS = "d4-pbmc/tech@library"
D3_DONOR_UNITS = "d3-ms/ood@donor"
COARSE = "#coarse"

GROUP_VIEWS = (D1_DONOR, D1_TECH, D4_TECH, D4_DONOR, D4_BOTH)
# The technology-level twin of a view, where it has one.
UNIT_TWIN = {D1_TECH: D1_TECH_UNITS, D4_TECH: D4_TECH_UNITS}
MIN_COUNTED = 3

FM_BETTER = "FM better"
B1_BETTER = "B1 better"
NOT_SHOWN = "no difference shown"


def v1_view(dataset: str) -> str:
    return f"{dataset}/ood"


def fold_view(fold: int, group: str) -> str:
    return f"d1-donor/f{fold}/{group}"


NEW_MODEL_VIEWS = (*(v1_view(d) for d in V1_DATASETS), D4_TECH)


@dataclass(frozen=True)
class Row:
    """One (view, model, budget): the seed mean of macro-F1 and its bootstrap replicates."""

    point: float
    reps: FloatArray
    n_seeds: int
    deterministic: bool


Rows = Mapping[tuple[str, str, str], Row]


def _est(prefix: str, e: hb.Estimate) -> dict[str, Any]:
    out: dict[str, Any] = {prefix: e.estimate, f"{prefix}_low": e.low, f"{prefix}_high": e.high}
    if e.p is not None:
        out[f"{prefix}_p"] = e.p
    return out


def decision(diff: float, p_adjusted: float) -> str:
    """The Stage 7 rule for a foundation-model row minus B1."""
    if p_adjusted > ALPHA:
        return NOT_SHOWN
    return FM_BETTER if diff > 0 else B1_BETTER


def minus(rows: Rows, view: str, model: str, other: str, k: str) -> tuple[float, FloatArray]:
    """(point, replicates) of `model` minus `other` on one view at one budget."""
    a, b = rows[(view, model, k)], rows[(view, other, k)]
    return a.point - b.point, a.reps - b.reps


def same_sign(overall: float, per_donor: Sequence[float]) -> bool:
    """True if every per-donor value is non-zero and has the sign of `overall`."""
    sign = np.sign(overall)
    return bool(sign != 0 and all(np.sign(v) == sign for v in per_donor))


def rows_table(rows: Rows) -> pd.DataFrame:
    """Seed mean and two-level interval of every row."""
    records = []
    for (view, model, k), row in rows.items():
        e = hb.interval(row.point, row.reps, CONFIDENCE)
        records.append(
            {
                "view": view,
                "model": model,
                "k": k,
                "seeds": row.n_seeds,
                "deterministic": row.deterministic,
                **_est("macro_f1", e),
            }
        )
    return pd.DataFrame(records)


def _holm_decisions(block: list[dict[str, Any]], prefix: str = "diff") -> None:
    adjusted = hb.holm([r[f"{prefix}_p"] for r in block])
    for r, p_adj in zip(block, adjusted, strict=True):
        r[f"{prefix}_p_holm"] = p_adj


def primary_table(rows: Rows) -> pd.DataFrame:
    """Each probe minus B1 on every new test group, every budget; Holm over the 24 tests
    of a group.

    `decision_cells` is the Stage 7 decision. On the D1-donor groups `decision` also
    requires the per-donor differences to share the sign of the pooled one; elsewhere the
    two are equal. `units_low` and `units_high` are the technology-level interval.
    """
    records = []
    for view in GROUP_VIEWS:
        group = view.split("/")[1]
        block = []
        for k in KS:
            for model in PROBES:
                point, reps = minus(rows, view, model, B1, k)
                r: dict[str, Any] = {
                    "view": view,
                    "k": k,
                    "model": model,
                    "role": "secondary" if view == D4_BOTH else "confirmatory",
                    **_est("diff", hb.difference(point, reps, CONFIDENCE)),
                }
                if view in UNIT_TWIN:
                    u_point, u_reps = minus(rows, UNIT_TWIN[view], model, B1, k)
                    units = hb.interval(u_point, u_reps, CONFIDENCE)
                    r["units_low"], r["units_high"] = units.low, units.high
                if view.startswith(FAMILY_D1):
                    per_donor = [minus(rows, fold_view(f, group), model, B1, k)[0] for f in FOLDS]
                    for f, value in zip(FOLDS, per_donor, strict=True):
                        r[f"diff_f{f}"] = value
                    r["same_sign"] = same_sign(point, per_donor)
                block.append(r)
        _holm_decisions(block)
        for r in block:
            r["decision_cells"] = decision(r["diff"], r["diff_p_holm"])
            needs_donors = "same_sign" in r and not r["same_sign"]
            r["decision"] = NOT_SHOWN if needs_donors else r["decision_cells"]
        records.extend(block)
    return pd.DataFrame(records)


def new_model_table(rows: Rows) -> pd.DataFrame:
    """The Stage 7 primary rule for the two new probes: 12 tests per test set, Holm.

    Test sets: the v1.0 OOD test sets of D1, D2 and D3 and the D4 technology group. On D3
    the same 12 tests are repeated with test donors as the resampled unit, and that
    decision is the reported one.
    """
    records = []
    for view in NEW_MODEL_VIEWS:
        block = []
        for k in KS:
            for model in NEW_PROBES:
                point, reps = minus(rows, view, model, B1, k)
                block.append(
                    {
                        "view": view,
                        "k": k,
                        "model": model,
                        **_est("diff", hb.difference(point, reps, CONFIDENCE)),
                    }
                )
        _holm_decisions(block)
        for r in block:
            r["decision_cells"] = decision(r["diff"], r["diff_p_holm"])
            r["decision"] = r["decision_cells"]
        if view == v1_view(D3):
            for r in block:
                point, reps = minus(rows, D3_DONOR_UNITS, r["model"], B1, r["k"])
                r.update(_est("donor", hb.difference(point, reps, CONFIDENCE)))
            _holm_decisions(block, "donor")
            for r in block:
                r["donor_decision"] = decision(r["diff"], r["donor_p_holm"])
                r["decision"] = r["donor_decision"]
                del r["donor"]  # the donor-level point estimate is the cell-level one
        records.extend(block)
    return pd.DataFrame(records)


_CONTRASTS = (
    (FAMILY_D1, D1_TECH, D1_DONOR, D1_TECH_UNITS),
    (FAMILY_D4, D4_TECH, D4_DONOR, D4_TECH_UNITS),
)


def _contrast(
    rows: Rows, tech: str, donor: str, model: str, k: str
) -> tuple[float, FloatArray, float, float]:
    t_point, t_reps = minus(rows, tech, model, B1, k)
    d_point, d_reps = minus(rows, donor, model, B1, k)
    return t_point - d_point, t_reps - d_reps, t_point, d_point


def contrast_table(rows: Rows) -> pd.DataFrame:
    """The shift contrast C for every foundation-model row.

    Roles: `confirmatory` for the four probes at full data (the E1 family on D1-donor, the
    E2 family on D4; Holm over the four); `secondary` for the probes at the few-shot
    budgets and the kNN rows; `exploratory` for fine-tuned scGPT. Only confirmatory rows
    carry a p-value. `counted` is the rule of E1 and E2 for one probe: adjusted p at most
    0.05, C below zero and, on D1-donor, C below zero in all four held-out donors.
    """
    records = []
    for family, tech, donor, tech_units in _CONTRASTS:
        block = []
        cells = [(m, k) for m in (*PROBES, *KNN) for k in KS] + [(FT, FULL)]
        for model, k in cells:
            if model == FT:
                role = "exploratory"
            else:
                role = "confirmatory" if model in PROBES and k == FULL else "secondary"
            point, reps, t_point, d_point = _contrast(rows, tech, donor, model, k)
            estimate = (
                hb.difference(point, reps, CONFIDENCE)
                if role == "confirmatory"
                else hb.interval(point, reps, CONFIDENCE)
            )
            _, u_reps, _, _ = _contrast(rows, tech_units, donor, model, k)
            units = hb.interval(point, u_reps, CONFIDENCE)
            r: dict[str, Any] = {
                "family": family,
                "model": model,
                "k": k,
                "role": role,
                "tech_diff": t_point,
                "donor_diff": d_point,
                **_est("contrast", estimate),
                "units_low": units.low,
                "units_high": units.high,
            }
            if family == FAMILY_D1:
                per_donor = [
                    _contrast(rows, fold_view(f, "tech"), fold_view(f, "donor"), model, k)[0]
                    for f in FOLDS
                ]
                for f, value in zip(FOLDS, per_donor, strict=True):
                    r[f"contrast_f{f}"] = value
                r["same_sign"] = same_sign(point, per_donor)
            block.append(r)
        tested = [r for r in block if r["role"] == "confirmatory"]
        _holm_decisions(tested, "contrast")
        for r in tested:
            r["counted"] = bool(
                r["contrast_p_holm"] <= ALPHA and r["contrast"] < 0 and r.get("same_sign", True)
            )
        records.extend(block)
    return pd.DataFrame(records)


def by_donor_table(rows: Rows, fold_donors: Mapping[int, str]) -> pd.DataFrame:
    """Per held-out donor of D1-donor: each foundation-model row minus B1 on the donor and
    on the technology group of that fold, and their contrast, with cell-level intervals.
    """
    records = []
    cells = [(m, k) for m in (*PROBES, *KNN) for k in KS] + [(FT, FULL)]
    for fold in FOLDS:
        tech, donor = fold_view(fold, "tech"), fold_view(fold, "donor")
        for model, k in cells:
            t_point, t_reps = minus(rows, tech, model, B1, k)
            d_point, d_reps = minus(rows, donor, model, B1, k)
            parts = {
                "tech_diff": (t_point, t_reps),
                "donor_diff": (d_point, d_reps),
                "contrast": (t_point - d_point, t_reps - d_reps),
            }
            for quantity, (point, reps) in parts.items():
                records.append(
                    {
                        "fold": fold,
                        "held_out_donor": fold_donors[fold],
                        "model": model,
                        "k": k,
                        "quantity": quantity,
                        **_est("value", hb.interval(point, reps, CONFIDENCE)),
                    }
                )
    return pd.DataFrame(records)


def secondary_table(rows: Rows) -> pd.DataFrame:
    """Descriptive differences with intervals and no p-value.

    Each foundation-model row minus the strongest baseline of its (view, budget), which is
    chosen on the test set as in Stage 7, and each kNN row minus B1.
    """
    records = []
    views: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
        (v, (*PROBES, *KNN), KNN) for v in GROUP_VIEWS
    ]
    views += [(v1_view(d), (*NEW_PROBES, *NEW_KNN), NEW_KNN) for d in V1_DATASETS]
    for view, models, knn in views:
        for k in KS:
            best = max(BASELINES, key=lambda m: rows[(view, m, k)].point)
            pairs = [(m, best, "strongest baseline") for m in models]
            pairs += [(m, B1, "B1") for m in knn]
            for model, other, kind in pairs:
                point, reps = minus(rows, view, model, other, k)
                records.append(
                    {
                        "view": view,
                        "k": k,
                        "model": model,
                        "comparator": other,
                        "comparator_kind": kind,
                        **_est("diff", hb.interval(point, reps, CONFIDENCE)),
                    }
                )
    return pd.DataFrame(records)


def exploratory_table(rows: Rows) -> pd.DataFrame:
    """Exploratory results at full data: intervals, no p-value, in no test family.

    Fine-tuned scGPT minus B1 on every new test group, and the coarse-label sensitivity
    on D4 (each probe minus B1 per group, and the shift contrast, with merged labels).
    """
    records = []
    for view in GROUP_VIEWS:
        point, reps = minus(rows, view, FT, B1, FULL)
        records.append(
            {
                "analysis": "scgpt-ft minus B1",
                "view": view,
                "model": FT,
                **_est("value", hb.interval(point, reps, CONFIDENCE)),
            }
        )
    coarse = [v + COARSE for v in (D4_TECH, D4_DONOR, D4_BOTH)]
    for model in PROBES:
        for view in coarse:
            point, reps = minus(rows, view, model, B1, FULL)
            records.append(
                {
                    "analysis": "coarse labels: probe minus B1",
                    "view": view,
                    "model": model,
                    **_est("value", hb.interval(point, reps, CONFIDENCE)),
                }
            )
        point, reps, _, _ = _contrast(rows, D4_TECH + COARSE, D4_DONOR + COARSE, model, FULL)
        records.append(
            {
                "analysis": "coarse labels: shift contrast",
                "view": FAMILY_D4 + COARSE,
                "model": model,
                **_est("value", hb.interval(point, reps, CONFIDENCE)),
            }
        )
    return pd.DataFrame(records)
