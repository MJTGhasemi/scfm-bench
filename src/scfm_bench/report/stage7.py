"""docs/REPORT.md and docs/REPORT_TABLES.md, generated (Stage 7; `make report`).

Usage: python -m scfm_bench.report.stage7 [--analysis results/analysis]

The report's prose is `docs/report/REPORT.template.md`; every `{{name}}` in it is replaced
by a block generated here from `results/analysis/*.parquet`, `results/summary.parquet` and
`results/timing/timings.parquet`. The template holds no number of its own. Figures go to
`docs/figures/`. A block whose inputs do not exist yet says so instead of a number.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from scfm_bench.analysis import verdicts
from scfm_bench.report import figures, overlap
from scfm_bench.report.donor import DonorSensitivity

logger = logging.getLogger(__name__)

DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
BASELINES = ("majority", "lr", "pca-knn", "mlp", "lightgbm", "scvi-lr")
FM_PRIMARY = ("scgpt-ft", "scgpt-ft-default", "scgpt-probe", "geneformer-probe")
FM_ALL = (*FM_PRIMARY, "scgpt-knn", "geneformer-knn")
KS = ("5", "10", "25", "50", "100", "full")
DET = "‡"
OVERLAP_SYMBOL = {overlap.PRESENT: "§", overlap.NOT_FOUND: "¶"}
SEMI = "*"
PLACEHOLDER = re.compile(r"\{\{([a-z0-9_]+)\}\}")


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(est: float, low: float, high: float) -> str:
    return f"{est:.3f} [{low:.3f}, {high:.3f}]"


def signed(est: float, low: float, high: float) -> str:
    return f"{est:+.3f} [{low:+.3f}, {high:+.3f}]"


def _md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def model_label(model: str, dataset: str, k: str = "full") -> str:
    mark = overlap.mark_for(model, dataset)
    label = model + (OVERLAP_SYMBOL[mark] if mark else "")
    if model == "scvi-lr" and k != "full":
        label += SEMI
    return label


class Report:
    def __init__(self, analysis: Path, summary: Path, timing: Path, figures_dir: Path) -> None:
        self.dir = analysis
        self.t = {p.stem: pd.read_parquet(p) for p in sorted(analysis.glob("*.parquet"))}
        self.meta = json.loads((analysis / "meta.json").read_text())
        # The v1.0 report and release documents describe D1 to D3 and the v1.0 models only.
        # The summary also holds the Stage 9 rows (other dataset names, and UCE and
        # TranscriptFormer on D1 to D3), which must not enter them.
        full = pd.read_parquet(summary)
        v1 = full["dataset"].isin(DATASETS) & full["model"].isin((*BASELINES, *FM_ALL))
        self.summary = full[v1].reset_index(drop=True)
        self.timing = pd.read_parquet(timing) if timing.is_file() else None
        self.figures_dir = figures_dir
        self.h1 = verdicts.h1(self.t["h1"])
        self.h2 = verdicts.h2(self.t["h2"], self.t["primary"])
        self.h3 = verdicts.h3(self.t["gap_comparisons"])
        self.donor = DonorSensitivity.load(analysis)

    # ---- small facts used in prose -------------------------------------------------
    def b_meta(self) -> str:
        m = self.meta
        return (
            f"{m['n_resamples']:,} replicates (generator seed {m['seed']}), "
            f"{int(m['confidence'] * 100)}% percentile intervals, Holm at {m['alpha']}; "
            f"{m['runs']:,} runs, {m['unique_predictions']:,} distinct prediction files"
        )

    def notation(self) -> str:
        return (
            f"{DET} all five seeds made identical predictions: the interval comes from "
            "resampling test cells only. "
            f"{OVERLAP_SYMBOL[overlap.PRESENT]} {overlap.PRESENT}. "
            f"{OVERLAP_SYMBOL[overlap.NOT_FOUND]} {overlap.NOT_FOUND}. "
            f"{SEMI} semi-supervised at k < full (scVI trained on every OOD training cell "
            "without labels)."
        )

    # ---- main table -----------------------------------------------------------------
    def _row(self, dataset: str, split: str, k: str, model: str) -> pd.Series:
        r = self.t["rows"]
        hit = r[(r.dataset == dataset) & (r.split == split) & (r.k == k) & (r.model == model)]
        if len(hit) != 1:
            raise KeyError(f"no row {dataset} {split} {k} {model}")
        return hit.iloc[0]

    def _cell(self, dataset: str, split: str, k: str, model: str) -> str:
        r = self._row(dataset, split, k, model)
        return ci(r.macro_f1, r.macro_f1_low, r.macro_f1_high) + (DET if r.deterministic else "")

    def main_table(self) -> str:
        rows = []
        for model in (*BASELINES, *FM_ALL):
            entry = {"model": model}
            for d in DATASETS:
                entry[d] = self._cell(d, "ood", "full", model)
                mark = overlap.mark_for(model, d)
                if mark:
                    entry[d] += OVERLAP_SYMBOL[mark]
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    # ---- primary --------------------------------------------------------------------
    def primary_compact(self) -> str:
        p = self.t["primary"]
        sym = {"FM better": " ▲", "B1 better": " ▼", "no difference shown": ""}
        out = []
        for d in DATASETS:
            for model in FM_PRIMARY:
                entry = {"dataset": d, "model": model_label(model, d)}
                for k in KS:
                    r = p[(p.dataset == d) & (p.model == model) & (p.k == k)].iloc[0]
                    entry[f"k={k}"] = f"{r['diff']:+.3f}{sym[r['decision']]}"
                out.append(entry)
        return _md(pd.DataFrame(out))

    def primary_counts(self) -> str:
        p = self.t["primary"]
        c = p.groupby(["dataset", "decision"]).size().unstack(fill_value=0)
        c = c.reindex(columns=["FM better", "no difference shown", "B1 better"], fill_value=0)
        return _md(c.reset_index())

    def primary_long(self) -> str:
        p = self.t["primary"]
        frame = pd.DataFrame(
            {
                "dataset": p.dataset,
                "k": p.k,
                "model": [model_label(m, d) for m, d in zip(p.model, p.dataset, strict=True)],
                "FM minus B1 [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(p["diff"], p.diff_low, p.diff_high, strict=True)
                ],
                "p": p.diff_p.map(lambda v: f"{v:.4f}"),
                "Holm p": p.diff_p_holm.map(lambda v: f"{v:.4f}"),
                "decision": p.decision,
            }
        )
        return _md(frame)

    # ---- secondary --------------------------------------------------------------------
    def secondary_long(self) -> str:
        s = self.t["secondary"]
        frame = pd.DataFrame(
            {
                "dataset": s.dataset,
                "k": s.k,
                "model": [model_label(m, d) for m, d in zip(s.model, s.dataset, strict=True)],
                "strongest baseline": [
                    model_label(b, d, k)
                    for b, d, k in zip(s.strongest_baseline, s.dataset, s.k, strict=True)
                ],
                "FM minus strongest baseline [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(s["diff"], s.diff_low, s.diff_high, strict=True)
                ],
            }
        )
        return _md(frame)

    def secondary_counts(self) -> str:
        s = self.t["secondary"].copy()
        s["above"] = s.diff_low > 0
        s["below"] = s.diff_high < 0
        g = s.groupby(["dataset", "model"]).agg(
            interval_above_zero=("above", "sum"), interval_below_zero=("below", "sum")
        )
        g = g.reset_index()
        g["model"] = [model_label(m, d) for m, d in zip(g.model, g.dataset, strict=True)]
        g.columns = ["dataset", "model", "budgets with FM ahead", "budgets with baseline ahead"]
        return _md(g)

    # ---- hypotheses -----------------------------------------------------------------
    def h1_block(self) -> str:
        t = self.h1.table
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "comparator": [model_label(m, d) for m, d in zip(t.model, t.dataset, strict=True)],
                "role": t.role,
                "comparator minus B1 [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(t["diff"], t.diff_low, t.diff_high, strict=True)
                ],
                "B1 at most 2 points behind": t.b1_not_more_than_2_behind.map(
                    {True: "yes", False: "no"}
                ),
                "literally within 2 points": t.literal_within_2.map({True: "yes", False: "no"}),
                "H1 on dataset": t.holds.map({True: "holds", False: "does not hold"}),
            }
        )
        c = self.h1.counts
        return (
            _md(frame) + f"\n\n**H1 {self.h1.overall}**: it holds on {c['datasets_holding']} of "
            f"{c['datasets']} datasets (needed: at least 2)."
        )

    def h2_block(self) -> str:
        t = self.h2.table
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "model": [model_label(m, d) for m, d in zip(t.model, t.dataset, strict=True)],
                "contrast: mean advantage k<=25 minus k>=50 [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(t.contrast, t.contrast_low, t.contrast_high, strict=True)
                ],
                "k of largest advantage": t.k_largest_advantage,
                "largest advantage over B1": t.largest_advantage.map(lambda v: f"{v:+.3f}"),
                "outcome": t.outcome,
            }
        )
        c = self.h2.counts
        return (
            _md(frame)
            + f"\n\n**H2 {self.h2.overall}**: supported in {c['supported']}, contradicted in "
            f"{c['contradicted']} and not shown in {c['not shown']} of {c['pairs']} "
            "(model, dataset) pairs (a majority is needed either way)."
        )

    def h3_block(self) -> str:
        t = self.h3.table
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "model": [model_label(m, d) for m, d in zip(t.model, t.dataset, strict=True)],
                "gap(FM) minus gap(B1) [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(t.gap_diff, t.gap_diff_low, t.gap_diff_high, strict=True)
                ],
                "Holm p": t.gap_diff_p_holm.map(lambda v: f"{v:.4f}"),
                "FM gap smaller (Holm)": t.fm_gap_smaller.map({True: "yes", False: "no"}),
                "FM gap larger (Holm)": t.fm_gap_larger.map({True: "yes", False: "no"}),
            }
        )
        c = self.h3.counts
        return (
            _md(frame) + f"\n\n**H3 {self.h3.overall}**: an FM gap is smaller than B1's on "
            f"{c['datasets_contradicted']} of {c['datasets']} datasets (H3 holds at 0, "
            "does not hold at 2 or more, mixed at 1)."
        )

    def verdict_line(self) -> str:
        return f"H1 **{self.h1.overall}**; H2 **{self.h2.overall}**; H3 **{self.h3.overall}**."

    # ---- gaps -----------------------------------------------------------------------
    def gaps_table(self) -> str:
        g = self.t["gaps"]
        rows = []
        for model in (*BASELINES, *FM_ALL):
            entry = {"model": model}
            for d in DATASETS:
                r = g[(g.dataset == d) & (g.model == model)].iloc[0]
                if np.isnan(r.gap_low):
                    entry[d] = f"{r.gap:+.3f} (no interval)"
                else:
                    entry[d] = signed(r.gap, r.gap_low, r.gap_high) + (
                        DET if r.deterministic else ""
                    )
                mark = overlap.mark_for(model, d)
                entry[d] += OVERLAP_SYMBOL[mark] if mark else ""
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    def gap_comparisons_long(self) -> str:
        g = self.t["gap_comparisons"]
        frame = pd.DataFrame(
            {
                "dataset": g.dataset,
                "model": [model_label(m, d) for m, d in zip(g.model, g.dataset, strict=True)],
                "baseline": g.baseline,
                "gap(FM) minus gap(baseline) [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(g.gap_diff, g.gap_diff_low, g.gap_diff_high, strict=True)
                ],
                "H3 test": g.h3_test.map({True: "yes (Holm)", False: "descriptive"}),
            }
        )
        return _md(frame)

    # ---- per class ------------------------------------------------------------------
    def per_class_counts(self) -> str:
        pc = self.t["per_class"]
        out = []
        for key, grp in pc.groupby(["dataset", "model", "rarity"], sort=False):
            d, m, rarity = (str(part) for part in key)
            out.append(
                {
                    "dataset": d,
                    "model": model_label(m, d),
                    "classes": rarity,
                    "n": len(grp),
                    "wins": int((grp.outcome == "win").sum()),
                    "ties": int((grp.outcome == "tie").sum()),
                    "losses": int((grp.outcome == "loss").sum()),
                }
            )
        frame = pd.DataFrame(out)
        rho = []
        for key, grp in pc.groupby(["dataset", "model"], sort=False):
            d, m = (str(part) for part in key)
            value = pd.Series(np.log10(grp.train_cells.to_numpy())).corr(
                pd.Series(grp["diff"].to_numpy()), method="spearman"
            )
            rho.append(
                {
                    "dataset": d,
                    "model": model_label(m, d),
                    "Spearman (log training cells, F1 difference)": f"{value:+.2f}",
                }
            )
        return _md(frame) + "\n\n" + _md(pd.DataFrame(rho))

    def per_class_long(self) -> str:
        pc = self.t["per_class"]
        frame = pd.DataFrame(
            {
                "dataset": pc.dataset,
                "model": [model_label(m, d) for m, d in zip(pc.model, pc.dataset, strict=True)],
                "cell type": pc.cell_type,
                "OOD training cells": pc.train_cells,
                "rarity": pc.rarity,
                "F1 FM": pc.fm_f1.map(f3),
                "F1 B1": pc.b1_f1.map(f3),
                "FM minus B1 [95% CI]": [
                    signed(a, b, c)
                    for a, b, c in zip(pc["diff"], pc.diff_low, pc.diff_high, strict=True)
                ],
                "outcome": pc.outcome,
            }
        )
        return _md(frame)

    # ---- label efficiency (appendix) ------------------------------------------------
    def rows_long(self) -> str:
        out = []
        for d in DATASETS:
            for model in (*BASELINES, *FM_ALL):
                entry = {"dataset": d, "model": model_label(model, d, "5")}
                for k in KS:
                    try:
                        entry[f"k={k}"] = self._cell(d, "ood", k, model)
                    except KeyError:
                        entry[f"k={k}"] = "-"
                out.append(entry)
        return _md(pd.DataFrame(out))

    # ---- cost -----------------------------------------------------------------------
    def cost_frame(self) -> pd.DataFrame | None:
        if self.timing is None:
            return None
        t = self.timing[self.timing.k == "full"].copy()
        r = self.t["rows"]
        r = r[(r.split == "ood") & (r.k == "full")]
        return t.merge(
            r[["dataset", "model", "macro_f1", "macro_f1_low", "macro_f1_high"]],
            on=["dataset", "model"],
            how="left",
        )

    def cost_table(self) -> str:
        if self.timing is None:
            return "_The timing pass has not run yet; no cost is reported._"
        t = self.timing.copy()
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "model": [model_label(m, d) for m, d in zip(t.model, t.dataset, strict=True)],
                "k": t.k,
                "wall-clock h": t.hours.map(lambda v: f"{v:.3f}"),
                "GPU-h": t.gpu_hours.map(lambda v: "-" if pd.isna(v) else f"{v:.3f}"),
                "USD at the pod rate": t.usd.map(lambda v: f"{v:.2f}"),
                "peak GPU memory GB": t.peak_gpu_gb.map(
                    lambda v: "-" if pd.isna(v) else f"{v:.1f}"
                ),
            }
        )
        return _md(frame)

    def timing_hardware(self) -> str:
        if self.timing is None:
            return "_The timing pass has not run yet._"
        h = self.timing.iloc[0]
        return (
            f"{len(self.timing)} runs, one at a time, on {h.gpu_device} "
            f"({h.cpu_note}); started {self.timing.started.min()} and ended "
            f"{self.timing.ended.max()} UTC."
        )

    def b1_search(self) -> str:
        t = self._optional("timing_b1_search")
        if t is None or t.empty:
            return "_The timing pass has not run yet._"
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "training cells": t.n_train,
                "penalty": t.penalty,
                "solver": t.solver,
                "candidates": t.candidates,
                "iterations (min to max)": [
                    f"{a} to {b}" for a, b in zip(t.n_iter_min, t.n_iter_max, strict=True)
                ],
                "iteration cap": t.max_iter,
                "candidates at the cap": t.at_cap,
                "selected": t.selected.map(lambda v: "yes" if v else ""),
                "time of these candidates": "not recorded",
                "fit time of the whole search, s": t.run_fit_s.map(lambda v: f"{v:,.0f}"),
            }
        )
        return _md(frame)

    def b1_single_fits(self) -> str:
        t = self._optional("timing_b1_single_fits")
        if t is None or t.empty:
            return "_No single-candidate B1 run was found._"
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "follow-up arm": t.arm,
                "training cells": t.n_train,
                "penalty": t.penalty,
                "solver": t.solver,
                "runs": t.runs,
                "iterations (min to max)": [
                    f"{a} to {b}" for a, b in zip(t.n_iter_min, t.n_iter_max, strict=True)
                ],
                "fit time of one candidate, s (min to max)": [
                    f"{a:,.0f} to {b:,.0f}" for a, b in zip(t.fit_s_min, t.fit_s_max, strict=True)
                ],
                "runs at a time": t.concurrent_jobs,
            }
        )
        return _md(frame)

    # ---- follow-ups -----------------------------------------------------------------
    def _optional(self, name: str) -> pd.DataFrame | None:
        return self.t.get(name)

    def followup_b(self) -> str:
        t = self._optional("followup_b")
        if t is None:
            return "_Follow-up (b) has not run yet._"
        frame = pd.DataFrame(
            {
                "dataset": t.dataset,
                "training set": t.arm,
                "training cells (mean over seeds)": t.n_train.map(lambda v: f"{v:.0f}"),
                "OOD macro-F1 [95% CI]": [
                    ci(a, b, c) + (DET if d else "")
                    for a, b, c, d in zip(
                        t.macro_f1, t.macro_f1_low, t.macro_f1_high, t.deterministic, strict=True
                    )
                ],
            }
        )
        out = _md(frame)
        c = self._optional("followup_b_contrasts")
        if c is not None:
            out += "\n\n" + _md(
                pd.DataFrame(
                    {
                        "dataset": c.dataset,
                        "contrast": c.contrast,
                        "difference [95% CI]": [
                            signed(a, b, d)
                            for a, b, d in zip(c["diff"], c.diff_low, c.diff_high, strict=True)
                        ],
                    }
                )
            )
        return out

    def followup_c(self) -> str:
        path = self.dir / "gf_knn_diag.json"
        parts = []
        if path.is_file():
            diag = json.loads(path.read_text())
            rows = []
            for split, s in diag["splits"].items():
                n = s["train_norm"]
                rows.append(
                    {
                        "split": split,
                        "validation macro-F1, raw": f3(s["val_macro_f1"]["raw"]),
                        "validation macro-F1, unit length": f3(s["val_macro_f1"]["unit_length"]),
                        "train norm median [5%, 95%]": (
                            f"{n['median']:.1f} [{n['p05']:.1f}, {n['p95']:.1f}]"
                        ),
                        "Spearman norm vs total counts": f"{n['spearman_total_counts']:+.2f}",
                        "Spearman norm vs detected genes": f"{n['spearman_detected_genes']:+.2f}",
                    }
                )
            parts.append(_md(pd.DataFrame(rows)))
        else:
            parts.append("_The diagnosis has not run yet._")
        t = self._optional("followup_c")
        if t is not None:
            parts.append(
                _md(
                    pd.DataFrame(
                        {
                            "split": t.split,
                            "k": t.k,
                            "geneformer-knn (main, raw) [95% CI]": [
                                ci(a, b, c)
                                for a, b, c in zip(t.main, t.main_low, t.main_high, strict=True)
                            ],
                            "sensitivity: unit length [95% CI]": [
                                ci(a, b, c)
                                for a, b, c in zip(
                                    t.macro_f1, t.macro_f1_low, t.macro_f1_high, strict=True
                                )
                            ],
                            "unit length minus raw [95% CI]": [
                                signed(a, b, c)
                                for a, b, c in zip(t["diff"], t.diff_low, t.diff_high, strict=True)
                            ],
                        }
                    )
                )
            )
        else:
            parts.append("_The sensitivity row has not run yet._")
        return "\n\n".join(parts)

    def followup_d(self) -> str:
        t = self._optional("followup_d")
        if t is None:
            return "_Follow-up (d) has not run yet._"
        return _md(
            pd.DataFrame(
                {
                    "variant": t.variant,
                    "model": [model_label(m, "d3-ms") for m in t.model],
                    "test cells": t.n_test,
                    "classes": t.n_classes,
                    "OOD macro-F1 [95% CI]": [
                        ci(a, b, c) + (DET if d else "")
                        for a, b, c, d in zip(
                            t.macro_f1,
                            t.macro_f1_low,
                            t.macro_f1_high,
                            t.deterministic,
                            strict=True,
                        )
                    ],
                    "probe minus B1 [95% CI]": [
                        "-" if pd.isna(a) else signed(a, b, c)
                        for a, b, c in zip(t["diff"], t.diff_low, t.diff_high, strict=True)
                    ],
                }
            )
        )

    # ---- donor-level sensitivity (post-hoc) ------------------------------------------
    def _donor(self, block: str, *args: str) -> str:
        if self.donor is None:
            return "_The donor-level sensitivity analysis has not run yet._"
        text: str = getattr(self.donor, block)(*args)
        return text

    def donor_d3_table(self) -> str:
        return self._donor("table")

    def donor_d3_h1(self) -> str:
        return self._donor("h1_table")

    def donor_d3_design(self) -> str:
        return self._donor("design")

    def donor_d3_outcome(self) -> str:
        return self._donor("outcome")

    def donor_d2_test(self) -> str:
        return self._donor("single_sample", "d2-immune")

    # ---- figures --------------------------------------------------------------------
    def make_figures(self) -> dict[str, str]:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        made = {}
        figures.label_efficiency(self.t["rows"], self.figures_dir / "label_efficiency.png")
        made["fig_label_efficiency"] = "label_efficiency.png"
        figures.robustness_gap(self.t["gaps"], self.figures_dir / "robustness_gap.png")
        made["fig_robustness_gap"] = "robustness_gap.png"
        figures.per_class(self.t["per_class"], self.figures_dir / "per_class.png")
        made["fig_per_class"] = "per_class.png"
        cost = self.cost_frame()
        if cost is not None:
            figures.cost_quality(cost, self.figures_dir / "cost_quality.png")
            made["fig_cost_quality"] = "cost_quality.png"
        return made

    def blocks(self) -> dict[str, Callable[[], str]]:
        names = [
            "b_meta",
            "notation",
            "main_table",
            "primary_compact",
            "primary_counts",
            "primary_long",
            "secondary_long",
            "secondary_counts",
            "h1_block",
            "h2_block",
            "h3_block",
            "verdict_line",
            "gaps_table",
            "gap_comparisons_long",
            "per_class_counts",
            "per_class_long",
            "rows_long",
            "cost_table",
            "timing_hardware",
            "b1_search",
            "b1_single_fits",
            "followup_b",
            "followup_c",
            "followup_d",
            "donor_d3_table",
            "donor_d3_h1",
            "donor_d3_design",
            "donor_d3_outcome",
            "donor_d2_test",
        ]
        return {n: getattr(self, n) for n in names}


def render(
    template: str,
    blocks: dict[str, Callable[[], str]],
    figures_made: dict[str, str],
    figures_rel: str,
) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in blocks:
            return blocks[name]()
        if name.startswith("fig_"):
            if name in figures_made:
                return f"![{name[4:].replace('_', ' ')}]({figures_rel}/{figures_made[name]})"
            return f"_Figure {name[4:]} is not available yet._"
        raise KeyError(f"unknown block {{{{{name}}}}} in the report template")

    return PLACEHOLDER.sub(replace, template)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate docs/REPORT.md and its tables.")
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.parquet"))
    parser.add_argument("--timing", type=Path, default=Path("results/timing/timings.parquet"))
    parser.add_argument("--templates", type=Path, default=Path("docs/report"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = Report(args.analysis, args.summary, args.timing, args.out / "figures")
    made = report.make_figures()
    for name in ("REPORT", "REPORT_TABLES"):
        template = (args.templates / f"{name}.template.md").read_text()
        text = render(template, report.blocks(), made, "figures")
        (args.out / f"{name}.md").write_text(text)
        logger.info("wrote %s", args.out / f"{name}.md")


if __name__ == "__main__":
    main()
