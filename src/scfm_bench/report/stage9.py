"""docs/REPORT_STAGE9.md and the Stage 9 blocks of the README, generated (sub-stage 9e).

Usage: python -m scfm_bench.report.stage9 [--check]

The prose is `docs/report/REPORT_STAGE9.template.md`; every `{{name}}` in it is replaced
by a table block or a single fact generated here from `results/analysis_stage9/` (the
tables of `eval/stage9.py`) and `results/summary.parquet`. The template holds no number of
its own. The verdicts on E1 to E3 are read from the analysis's `meta.json`, where the
rules of docs/PLAN_STAGE9.md section 7 put them; nothing here decides anything.

Fact names: `s9_c_<family>_<model>` is a shift contrast at full data with its interval
(`s9_cp_` its Holm-adjusted p); `s9_f1_<view>_<model>` a full-data macro-F1 (`s9_f1ci_`
with the interval); `s9_adv_<view>_<k>_<model>` a probe minus B1 with its interval.
`<family>` is d1 or d4; `<view>` is d1donor, d1tech, d4tech, d4donor, d4both, v1d1, v1d2
or v1d3; model names use underscores.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.eval import stage9_posthoc
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.report import overlap
from scfm_bench.report.stage7 import DET, PLACEHOLDER, SEMI, _md, ci, f3, signed
from scfm_bench.report.stage9_posthoc import PosthocBlocks

logger = logging.getLogger(__name__)

TEMPLATE = "REPORT_STAGE9.template.md"
OUTPUT = Path("docs/REPORT_STAGE9.md")
VIEW_KEYS = {
    t9.D1_DONOR: "d1donor",
    t9.D1_TECH: "d1tech",
    t9.D4_TECH: "d4tech",
    t9.D4_DONOR: "d4donor",
    t9.D4_BOTH: "d4both",
    t9.v1_view("d1-pancreas"): "v1d1",
    t9.v1_view("d2-immune"): "v1d2",
    t9.v1_view("d3-ms"): "v1d3",
}
VIEW_NAMES = {
    t9.D1_DONOR: "D1-donor, donor shift (pooled held-out donors)",
    t9.D1_TECH: "D1-donor, technology shift (four folds stacked)",
    t9.D4_TECH: "D4 `tech`",
    t9.D4_DONOR: "D4 `donor`",
    t9.D4_BOTH: "D4 `both`",
    t9.v1_view("d1-pancreas"): "D1 OOD (v1.0 split)",
    t9.v1_view("d2-immune"): "D2 OOD (v1.0 split)",
    t9.v1_view("d3-ms"): "D3 OOD (v1.0 split)",
}
FAMILY_KEYS = {t9.FAMILY_D1: "d1", t9.FAMILY_D4: "d4"}
SYMBOL = {t9.FM_BETTER: " ▲", t9.B1_BETTER: " ▼", t9.NOT_SHOWN: ""}
MARKS = ("§", "‖", "†")
STAGE9_DATASETS = ("d1-donor-f1", "d1-donor-f2", "d1-donor-f3", "d1-donor-f4", "d4-pbmc")
NEW_MODELS = (*t9.NEW_PROBES, *t9.NEW_KNN)


def _key(model: str) -> str:
    return model.replace("-", "_")


def _p(value: float) -> str:
    return f"{value:.4f}"


def _yes(flag: object) -> str:
    return "yes" if bool(flag) else "no"


def _holds(flag: object) -> str:
    return "holds" if bool(flag) else "does not hold"


class Stage9Report(PosthocBlocks):
    """Blocks and facts of the Stage 9 write-up, from the analysis tables."""

    def __init__(self, analysis: Path, summary: Path) -> None:
        self.t = {p.stem: pd.read_parquet(p) for p in sorted(analysis.glob("*.parquet"))}
        self.meta = json.loads((analysis / "meta.json").read_text())
        self.verdicts = self.meta["verdicts"]
        self.posthoc = json.loads((analysis / stage9_posthoc.META).read_text())
        full = pd.read_parquet(summary)
        stage9 = full["dataset"].isin(STAGE9_DATASETS) | full["model"].isin(NEW_MODELS)
        self.summary = full[stage9].reset_index(drop=True)
        self._marks = {mark: MARKS[i] for i, mark in enumerate(overlap.STAGE9_MARK_TEXTS)}

    # ---- lookups ----------------------------------------------------------------------
    def _row(self, view: str, model: str, k: str = t9.FULL) -> pd.Series:
        r = self.t["rows"]
        hit = r[(r["view"] == view) & (r["model"] == model) & (r["k"] == k)]
        if len(hit) != 1:
            raise KeyError(f"no row {view} {model} {k}")
        return hit.iloc[0]

    def _label(self, model: str, view: str, k: str = t9.FULL) -> str:
        mark = overlap.stage9_mark(model, view)
        label = model + (self._marks[mark] if mark else "")
        return label + (SEMI if model == "scvi-lr" and k != t9.FULL else "")

    def _cell(self, view: str, model: str, k: str = t9.FULL) -> str:
        r = self._row(view, model, k)
        return ci(r.macro_f1, r.macro_f1_low, r.macro_f1_high) + (DET if r.deterministic else "")

    # ---- facts ------------------------------------------------------------------------
    def facts(self) -> dict[str, str]:
        m, v = self.meta, self.verdicts
        runs = self.summary.drop_duplicates("run_id")
        on_new = runs["dataset"].isin(STAGE9_DATASETS)
        fm = ~runs["model"].isin((*t9.BASELINES, t9.B0))
        out = {
            "s9_n_resamples": f"{m['n_resamples']:,}",
            "s9_seed": str(m["seed"]),
            "s9_confidence_pct": f"{int(m['confidence'] * 100)}%",
            "s9_alpha": str(m["alpha"]),
            "s9_min_cells": str(m["secondary_min_test_cells_per_class"]),
            "s9_git_sha": str(m.get("git_sha", "unknown"))[:7],
            "s9_summary_rows_compared": f"{m['summary_check']['rows_compared']:,}",
            "s9_runs_total": f"{len(runs):,}",
            "s9_runs_baseline": f"{int((on_new & ~fm).sum()):,}",
            "s9_runs_frozen_new_sets": f"{int((on_new & fm & (runs['model'] != t9.FT)).sum()):,}",
            "s9_runs_new_models_v1": f"{int((~on_new).sum()):,}",
            "s9_runs_ft": f"{int((runs['model'] == t9.FT).sum()):,}",
            "s9_claim": v["claim"],
            "s9_needed": str(v["E1"]["needed"]),
            "s9_e3_verdict": _holds(v["E3"]["holds"]),
            "s9_e3_tech_side": _holds(v["E3"]["technology_side_holds"]),
            "s9_e3_d3_side": _holds(v["E3"]["d3_side_holds"]),
            "s9_e3_tech_fm_better": str(v["E3"]["technology_side_fm_better"]),
            "s9_e3_tech_tests": str(v["E3"]["technology_side_tests"]),
            "s9_e3_d3_cells": str(v["E3"]["d3_fm_better_cells"]),
            "s9_e3_d3_donors": str(v["E3"]["d3_fm_better_donors"]),
            "s9_e3_d3_tests": str(v["E3"]["d3_tests"]),
        }
        for name in ("E1", "E2"):
            e = name.lower()
            out[f"s9_{e}_verdict"] = _holds(v[name]["holds"])
            out[f"s9_{e}_counted"] = str(v[name]["counted"])
            out[f"s9_{e}_below_zero"] = str(v[name]["below_zero"])
            out[f"s9_{e}_significant"] = str(v[name]["significant_below_zero"])
            out[f"s9_{e}_probes"] = str(v[name]["probes"])
        tested = self.t["contrast"]
        tested = tested[tested["role"] == "confirmatory"]
        for family, key in FAMILY_KEYS.items():
            mine = tested[tested["family"] == family]
            above = (mine["contrast"] > 0) & (mine["contrast_p_holm"] <= m["alpha"])
            out[f"s9_{key}_above_zero_significant"] = str(int(above.sum()))
        for fold, donor in m["fold_donors"].items():
            out[f"s9_donor_f{fold}"] = donor
        c = self.t["contrast"]
        for _, r in c[c["k"] == t9.FULL].iterrows():
            name = f"{FAMILY_KEYS[r.family]}_{_key(r.model)}"
            out[f"s9_c_{name}"] = signed(r.contrast, r.contrast_low, r.contrast_high)
            if r.role == "confirmatory":
                out[f"s9_cp_{name}"] = _p(r.contrast_p_holm)
        rows = self.t["rows"]
        for _, r in rows[rows["view"].isin(list(VIEW_KEYS)) & (rows["k"] == t9.FULL)].iterrows():
            name = f"{VIEW_KEYS[r['view']]}_{_key(r.model)}"
            out[f"s9_f1_{name}"] = f3(r.macro_f1)
            out[f"s9_f1ci_{name}"] = ci(r.macro_f1, r.macro_f1_low, r.macro_f1_high)
        for table in ("primary", "new_models"):
            for _, r in self.t[table].iterrows():
                name = f"{VIEW_KEYS[r['view']]}_{r.k}_{_key(r.model)}"
                out[f"s9_adv_{name}"] = signed(r["diff"], r.diff_low, r.diff_high)
        views = self.t["views"]
        units = dict(zip(views["view"], views["n_units"].astype(int), strict=True))
        classes = dict(zip(views["view"], views["n_classes"].astype(int), strict=True))
        for view, key in VIEW_KEYS.items():
            out[f"s9_cells_{key}"] = f"{units[view]:,}"
            out[f"s9_classes_{key}"] = str(classes[view])
        # With four donors a two-sided sign test cannot go below this p (plan, section 4).
        out["s9_sign_test_min_p"] = str(2 * 0.5 ** len(t9.FOLDS))
        return {**out, **self.posthoc_facts()}

    # ---- blocks -----------------------------------------------------------------------
    def s9_notation(self) -> str:
        marks = " ".join(f"{symbol} {text}." for text, symbol in self._marks.items())
        return (
            f"{DET} all five seeds made identical predictions: the interval comes from "
            f"resampling test cells only. {marks} {SEMI} semi-supervised at k < full. "
            "▲ FM better, ▼ B1 better, no symbol: no difference shown."
        )

    def s9_verdicts(self) -> str:
        v = self.verdicts
        rows = []
        for name, role in (("E1", "primary"), ("E2", "secondary, supporting")):
            e = v[name]
            rows.append(
                {
                    "prediction": name,
                    "role": role,
                    "verdict": _holds(e["holds"]),
                    "basis": (
                        f"{e['counted']} of {e['probes']} probes counted "
                        f"(at least {e['needed']} needed); contrast below zero for "
                        f"{e['below_zero']}, significantly so for {e['significant_below_zero']}"
                    ),
                }
            )
        e = v["E3"]
        rows.append(
            {
                "prediction": "E3",
                "role": "confirmatory, separate question",
                "verdict": _holds(e["holds"]),
                "basis": (
                    f"technology side {_holds(e['technology_side_holds'])} "
                    f"({e['technology_side_fm_better']} of {e['technology_side_tests']} "
                    f'comparisons "FM better"); D3 side {_holds(e["d3_side_holds"])} '
                    f'("FM better" for {e["d3_fm_better_cells"]} of {e["d3_tests"]} over '
                    f"cells and {e['d3_fm_better_donors']} of {e['d3_tests']} over donors)"
                ),
            }
        )
        return _md(pd.DataFrame(rows))

    def _contrast(self, family: str) -> str:
        c = self.t["contrast"]
        c = c[(c["family"] == family) & (c["role"] == "confirmatory")]
        tech = t9.D1_TECH if family == t9.FAMILY_D1 else t9.D4_TECH
        rows = []
        for _, r in c.iterrows():
            entry = {
                "probe": self._label(r.model, tech),
                "probe minus B1, technology": f"{r.tech_diff:+.3f}",
                "probe minus B1, donor": f"{r.donor_diff:+.3f}",
                "contrast C [95% CI]": signed(r.contrast, r.contrast_low, r.contrast_high),
                "Holm p": _p(r.contrast_p_holm),
                "CI, technologies as units": f"[{r.units_low:+.3f}, {r.units_high:+.3f}]",
            }
            if family == t9.FAMILY_D1:
                per_donor = ", ".join(f"{r[f'contrast_f{f}']:+.3f}" for f in t9.FOLDS)
                entry["C per held-out donor (folds 1 to 4)"] = per_donor
                entry["same sign in all four"] = _yes(r.same_sign)
            entry["counted"] = _yes(r.counted)
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_contrast_d1(self) -> str:
        return self._contrast(t9.FAMILY_D1)

    def s9_contrast_d4(self) -> str:
        return self._contrast(t9.FAMILY_D4)

    def s9_e3_table(self) -> str:
        n = self.t["new_models"]
        rows = []
        for _, r in n[n["k"] == t9.FULL].iterrows():
            on_d3 = r["view"] == t9.v1_view(t9.D3)
            rows.append(
                {
                    "test set": VIEW_NAMES[r["view"]],
                    "probe": self._label(r.model, r["view"]),
                    "probe minus B1 [95% CI]": signed(r["diff"], r.diff_low, r.diff_high),
                    "Holm p (12 tests)": _p(r.diff_p_holm),
                    "decision over cells": r.decision_cells,
                    "CI over donors": (
                        f"[{r.donor_low:+.3f}, {r.donor_high:+.3f}]" if on_d3 else "-"
                    ),
                    "decision over donors": r.donor_decision if on_d3 else "-",
                }
            )
        return _md(pd.DataFrame(rows))

    def _scores(self, views: Sequence[str], models: Sequence[str]) -> str:
        rows = []
        for model in models:
            entry = {"model": model}
            for view in views:
                mark = overlap.stage9_mark(model, view)
                entry[VIEW_NAMES[view]] = self._cell(view, model) + (
                    self._marks[mark] if mark else ""
                )
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_scores_new_sets(self) -> str:
        models = (t9.B0, *t9.BASELINES, *t9.PROBES, *t9.KNN, t9.FT)
        return self._scores(t9.GROUP_VIEWS, models)

    def s9_scores_v1(self) -> str:
        views = [t9.v1_view(d) for d in t9.V1_DATASETS]
        return self._scores(views, (*t9.BASELINES, *t9.NEW_PROBES, *t9.NEW_KNN))

    def _compact(self, table: str, views: Sequence[str], models: Sequence[str]) -> str:
        p = self.t[table]
        rows = []
        for view in views:
            for model in models:
                entry = {"test set": VIEW_NAMES[view], "probe": self._label(model, view)}
                for k in t9.KS:
                    r = p[(p["view"] == view) & (p["model"] == model) & (p["k"] == k)].iloc[0]
                    entry[f"k={k}"] = f"{r['diff']:+.3f}{SYMBOL[r['decision']]}"
                rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_primary_compact(self) -> str:
        return self._compact("primary", t9.GROUP_VIEWS, t9.PROBES)

    def s9_new_models_compact(self) -> str:
        return self._compact("new_models", t9.NEW_MODEL_VIEWS, t9.NEW_PROBES)

    def s9_primary_counts(self) -> str:
        frames = []
        for table in ("primary", "new_models"):
            p = self.t[table]
            c = p.groupby(["view", "decision"]).size().unstack(fill_value=0)
            c = c.reindex(columns=[t9.FM_BETTER, t9.NOT_SHOWN, t9.B1_BETTER], fill_value=0)
            c.insert(0, "tests", c.sum(axis=1))
            c.insert(0, "family", "four probes" if table == "primary" else "two new probes")
            frames.append(c.reset_index())
        out = pd.concat(frames)
        out["view"] = out["view"].map(VIEW_NAMES)
        return _md(out.rename(columns={"view": "test set"}))

    def s9_primary_long(self) -> str:
        p = self.t["primary"]
        frame = pd.DataFrame(
            {
                "test set": p["view"].map(VIEW_NAMES),
                "k": p["k"],
                "probe": [self._label(m, v) for m, v in zip(p["model"], p["view"], strict=True)],
                "probe minus B1 [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(p["diff"], p["diff_low"], p["diff_high"], strict=True)
                ],
                "Holm p (24 tests)": p["diff_p_holm"].map(_p),
                "decision over cells": p["decision_cells"],
                "same sign in all four donors": [
                    "-" if pd.isna(s) else _yes(s) for s in p["same_sign"]
                ],
                "decision": p["decision"],
            }
        )
        return _md(frame)

    def s9_by_donor(self) -> str:
        b = self.t["by_donor"]
        b = b[b["k"] == t9.FULL]
        names = (
            ("tech_diff", "probe minus B1, technology"),
            ("donor_diff", "probe minus B1, donor"),
            ("contrast", "contrast C"),
        )
        rows = []
        for model in t9.PROBES:
            for fold in t9.FOLDS:
                block = b[(b["model"] == model) & (b["fold"] == fold)]
                entry = {
                    "probe": model,
                    "fold": fold,
                    "held-out donor": block["held_out_donor"].iloc[0],
                }
                for quantity, name in names:
                    r = block[block["quantity"] == quantity].iloc[0]
                    entry[name] = signed(r.value, r.value_low, r.value_high)
                rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_contrast_secondary(self) -> str:
        c = self.t["contrast"]
        rows = []
        for family in (t9.FAMILY_D1, t9.FAMILY_D4):
            mine = c[(c["family"] == family) & (c["model"] != t9.FT)]
            for model in (*t9.PROBES, *t9.KNN):
                entry = {"family": family, "model": model}
                for k in t9.KS:
                    r = mine[(mine["model"] == model) & (mine["k"] == k)].iloc[0]
                    entry[f"k={k}"] = signed(r.contrast, r.contrast_low, r.contrast_high)
                rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_secondary(self) -> str:
        s = self.t["secondary"]
        s = s[s["k"] == t9.FULL]
        frame = pd.DataFrame(
            {
                "test set": s["view"].map(VIEW_NAMES),
                "model": [self._label(m, v) for m, v in zip(s["model"], s["view"], strict=True)],
                "compared with": [
                    f"{c} ({kind})"
                    for c, kind in zip(s["comparator"], s["comparator_kind"], strict=True)
                ],
                "difference [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(s["diff"], s["diff_low"], s["diff_high"], strict=True)
                ],
            }
        )
        return _md(frame)

    @staticmethod
    def _where(view: str) -> str:
        base = view.removesuffix(t9.COARSE)
        name = VIEW_NAMES.get(base, "D4, `tech` against `donor`" if base == t9.FAMILY_D4 else base)
        return name + (", coarse labels" if view.endswith(t9.COARSE) else "")

    def s9_exploratory(self) -> str:
        e = self.t["exploratory"]
        frame = pd.DataFrame(
            {
                "analysis": e["analysis"],
                "where": [self._where(v) for v in e["view"]],
                "model": e["model"],
                "value [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(e["value"], e["value_low"], e["value_high"], strict=True)
                ],
            }
        )
        c = self.t["contrast"]
        ft = c[c["role"] == "exploratory"]
        extra = pd.DataFrame(
            {
                "analysis": "scgpt-ft: shift contrast",
                "where": ft["family"],
                "model": ft["model"],
                "value [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(
                        ft["contrast"], ft["contrast_low"], ft["contrast_high"], strict=True
                    )
                ],
            }
        )
        return _md(pd.concat([frame, extra]))

    def s9_by_technology(self) -> str:
        views = self.t["views"]
        names = [
            v
            for v in views["view"]
            if v.startswith((f"{t9.D1_TECH}/", "d4-pbmc/library/")) or v.startswith("d1-donor/f")
        ]
        rows = []
        for view in names:
            info = views[views["view"] == view].iloc[0]
            entry = {
                "test cells": view,
                "cells": f"{int(info.n_units):,}",
                "classes": int(info.n_classes),
            }
            for model in (t9.B1, *t9.PROBES):
                entry[model] = self._cell(view, model)
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_views(self) -> str:
        views = self.t["views"]
        views = views[views["view"].isin(list(VIEW_KEYS))]
        frame = pd.DataFrame(
            {
                "test set": views["view"].map(VIEW_NAMES),
                "cells": views["n_units"].map(lambda n: f"{int(n):,}"),
                "predictions per seed": views["n_predictions"].map(lambda n: f"{int(n):,}"),
                "classes": views["n_classes"],
            }
        )
        return _md(frame)

    def s9_readme_summary(self) -> str:
        """The README's result lines: the three verdicts and the claim, from the rules."""
        v = self.verdicts
        lines = [
            f"- **E1 {_holds(v['E1']['holds'])}.** Probes counted on D1-donor: "
            f"{v['E1']['counted']} of {v['E1']['probes']}; at least "
            f"{v['E1']['needed']} were needed.",
            f"- **E2 {_holds(v['E2']['holds'])}.** Probes counted on D4: "
            f"{v['E2']['counted']} of {v['E2']['probes']}.",
            f"- **E3 {_holds(v['E3']['holds'])}.** Technology side: "
            f"{_holds(v['E3']['technology_side_holds'])}. D3 side: "
            f"{_holds(v['E3']['d3_side_holds'])}.",
            f"- **What may be claimed.** {v['claim']}",
        ]
        return "\n".join(lines)

    def s9_reading(self) -> str:
        """What the plan said each outcome would mean (section 7), chosen by the verdicts."""
        v = self.verdicts
        lines = []
        if not v["E1"]["holds"]:
            lines.append(
                "- E1 fails. The plan's reading: the probes' deficit on pancreas is not "
                "specific to technology shift."
            )
        elif v["E2"]["holds"]:
            lines.append(
                "- E1 and E2 hold. The plan's reading: kind of shift is the better "
                "explanation in these two tissues."
            )
        else:
            lines.append(
                "- E1 holds and E2 fails. The plan's reading: the v1.0 pancreas result looks "
                "tissue- or dataset-specific. Probes counted on blood: "
                f"{v['E2']['counted']} of {v['E2']['probes']}, against "
                f"{v['E1']['counted']} of {v['E1']['probes']} on pancreas."
            )
        n = self.t["new_models"]
        full = n[n["k"] == t9.FULL]
        tech = full[full["view"].isin([t9.v1_view("d1-pancreas"), t9.D4_TECH])]
        better = tech[tech["decision_cells"] == t9.FM_BETTER]
        if len(better):
            where = "; ".join(f"{r.model} on {VIEW_NAMES[r['view']]}" for _, r in better.iterrows())
            other = tech[tech["decision_cells"] != t9.FM_BETTER]
            rest = "; ".join(
                f"{r.model} on {VIEW_NAMES[r['view']]} ({r.decision_cells})"
                for _, r in other.iterrows()
            )
            lines.append(
                "- E3 fails on the technology side. The plan's reading: a newer frozen model "
                f'closes the gap that scGPT and Geneformer left. "FM better" at full data: '
                f"{where}. Not so: {rest}."
            )
        elif v["E3"]["holds"]:
            lines.append(
                "- E3 holds: the two newer probes repeat the v1.0 pattern (not ahead of B1 "
                "under technology shift, ahead of it on D3)."
            )
        if not v["E3"]["d3_side_holds"]:
            lines.append(
                '- E3 fails on D3: not both new probes are "FM better" there over cells and '
                "over donors."
            )
        elif not v["E3"]["holds"]:
            lines.append(
                '- The D3 side of E3 holds: both new probes are "FM better" than B1 on D3 at '
                "full data, over cells and over donors."
            )
        return "\n".join(lines)

    def blocks(self) -> dict[str, Callable[[], str]]:
        names = [n for n in dir(self) if n.startswith("s9_")]
        return {n: getattr(self, n) for n in names}


def render(template: str, report: Stage9Report) -> str:
    """Fill every `{{name}}`; a name that is neither a block nor a fact raises KeyError."""
    blocks, facts = report.blocks(), report.facts()

    def replace(match: object) -> str:
        name = match.group(1)  # type: ignore[attr-defined]
        if name in facts:
            return facts[name]
        if name in blocks:
            return str(blocks[name]())
        raise KeyError(f"unknown name {{{{{name}}}}} in the Stage 9 template")

    return PLACEHOLDER.sub(replace, template)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate docs/REPORT_STAGE9.md.")
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis_stage9"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.parquet"))
    parser.add_argument("--templates", type=Path, default=Path("docs/report"))
    parser.add_argument("--check", action="store_true", help="fail if the file is out of date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    text = render(
        (args.templates / TEMPLATE).read_text(), Stage9Report(args.analysis, args.summary)
    )
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text() != text:
            sys.exit(f"out of date, run `make stage9-report`: {OUTPUT}")
        return
    OUTPUT.write_text(text)
    logger.info("wrote %s (%d words)", OUTPUT, len(text.split()))


if __name__ == "__main__":
    main()
