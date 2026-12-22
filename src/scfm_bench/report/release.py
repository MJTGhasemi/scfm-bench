"""README.md, docs/ARTICLE.md and docs/WEBSITE_CARD.md, generated (Stage 8; `make release-docs`).

Usage: python -m scfm_bench.report.release [--check]

The prose of each file is a template under `docs/report/`. Every `{{name}}` in a template is
replaced by a table block of the Stage 7 report (`report/stage7.py`), by a block defined
here, or by a single fact (one formatted number or word) read from `results/analysis/`,
`results/summary.parquet`, `results/timing/timings.parquet`, `data/manifest.json` and
`docs/repro_check.json`.
The templates hold no result of their own; an unknown name is an error. `--check` writes
nothing and fails if a file on disk differs from what would be generated.

Fact names: `f1_<d>_<model>` is the OOD macro-F1 with full labels (`f1ci_` adds the
interval, `f1_<d>_k<k>_<model>` is a few-shot budget); `adv_<d>_<k>_<model>` is a primary
foundation-model row minus logistic regression (`advci_` adds the interval); `gap_`,
`gapdiff_` and `gapdiffci_` are the robustness gaps; `sec_` is a foundation-model row minus
the strongest baseline of its cell (`secbase_` names it); `h_` and `usd_` are the timing pass;
`sens_d3_<variant>_<model>` is a probe minus logistic regression in a D3 sensitivity check
(`noq`: uncertain labels removed; `keep`: the two rare classes kept).
`<d>` is d1, d2 or d3 and model names use underscores.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from scfm_bench.report import overlap
from scfm_bench.report.stage7 import (
    BASELINES,
    FM_ALL,
    OVERLAP_SYMBOL,
    PLACEHOLDER,
    Report,
    _md,
    ci,
    f3,
    signed,
)
from scfm_bench.report.stage9 import Stage9Report

logger = logging.getLogger(__name__)

SHORT = {"d1-pancreas": "d1", "d2-immune": "d2", "d3-ms": "d3"}
OUTPUTS = {
    "README.template.md": Path("README.md"),
    "ARTICLE.template.md": Path("docs/ARTICLE.md"),
    "WEBSITE_CARD.template.md": Path("docs/WEBSITE_CARD.md"),
}


def _key(model: str) -> str:
    return model.replace("-", "_")


class Release(Report):
    """The Stage 7 report's tables plus the facts and blocks of the release documents."""

    def __init__(
        self,
        analysis: Path,
        summary: Path,
        timing: Path,
        figures_dir: Path,
        repro: Path,
        manifest: Path,
        stage9: Path | None = None,
    ) -> None:
        super().__init__(analysis, summary, timing, figures_dir)
        # The README's Stage 9 section (results/analysis_stage9/, beside the v1.0 tables).
        self.stage9 = Stage9Report(stage9 or analysis.parent / "analysis_stage9", summary)
        self.manifest = json.loads(manifest.read_text())["datasets"]
        self.repro = json.loads(repro.read_text()) if repro.is_file() else None

    # ---- single facts ---------------------------------------------------------------
    def facts(self) -> dict[str, str]:
        out: dict[str, str] = {}
        out.update(self._score_facts())
        out.update(self._comparison_facts())
        out.update(self._verdict_facts())
        out.update(self._cost_facts())
        out.update(self._run_facts())
        out.update(self._sensitivity_facts())
        out.update(self._data_facts())
        out.update(self._donor_facts())
        out.update(self._repro_facts())
        out.update(self.stage9.facts())
        return out

    def _score_facts(self) -> dict[str, str]:
        out = {}
        rows = self.t["rows"]
        for _, r in rows[rows.split == "ood"].iterrows():
            d, m = SHORT[r.dataset], _key(r.model)
            name = f"{d}_{m}" if r.k == "full" else f"{d}_k{r.k}_{m}"
            out[f"f1_{name}"] = f3(r.macro_f1)
            out[f"f1ci_{name}"] = ci(r.macro_f1, r.macro_f1_low, r.macro_f1_high)
        for _, g in self.t["gaps"].iterrows():
            out[f"gap_{SHORT[g.dataset]}_{_key(g.model)}"] = f"{g.gap:+.3f}"
        return out

    def _comparison_facts(self) -> dict[str, str]:
        out = {}
        p = self.t["primary"]
        for _, r in p.iterrows():
            name = f"{SHORT[r.dataset]}_{r.k}_{_key(r.model)}"
            out[f"adv_{name}"] = f"{r['diff']:+.3f}"
            out[f"advci_{name}"] = signed(r["diff"], r.diff_low, r.diff_high)
        names = {
            "FM better": "fm_better",
            "no difference shown": "no_diff",
            "B1 better": "b1_better",
        }
        for dataset, d in SHORT.items():
            mine = p[p.dataset == dataset]
            out[f"n_tests_{d}"] = str(len(mine))
            for decision, name in names.items():
                out[f"n_{name}_{d}"] = str(int((mine.decision == decision).sum()))
                full = mine[(mine.k == "full") & (mine.decision == decision)]
                out[f"n_{name}_full_{d}"] = str(len(full))
        for _, r in self.t["secondary"].iterrows():
            name = f"{SHORT[r.dataset]}_{r.k}_{_key(r.model)}"
            out[f"sec_{name}"] = signed(r["diff"], r.diff_low, r.diff_high)
            out[f"secbase_{name}"] = r.strongest_baseline
        g = self.t["gap_comparisons"]
        for _, r in g[g.h3_test].iterrows():
            name = f"{SHORT[r.dataset]}_{_key(r.model)}"
            out[f"gapdiff_{name}"] = f"{r.gap_diff:+.3f}"
            out[f"gapdiffci_{name}"] = signed(r.gap_diff, r.gap_diff_low, r.gap_diff_high)
        for _, r in self.h1.table.iterrows():
            name = f"{SHORT[r.dataset]}_{_key(r.model)}"
            out[f"h1ci_{name}"] = signed(r["diff"], r.diff_low, r.diff_high)
        return out

    def _verdict_facts(self) -> dict[str, str]:
        out = {
            "h1_overall": self.h1.overall,
            "h2_overall": self.h2.overall,
            "h3_overall": self.h3.overall,
            "h1_holding": str(self.h1.counts["datasets_holding"]),
            "n_datasets": str(self.h1.counts["datasets"]),
            "h2_supported": str(self.h2.counts["supported"]),
            "h2_contradicted": str(self.h2.counts["contradicted"]),
            "h2_not_shown": str(self.h2.counts["not shown"]),
            "h2_pairs": str(self.h2.counts["pairs"]),
            "h3_smaller_datasets": str(self.h3.counts["datasets_contradicted"]),
        }
        on_d1 = int(
            (
                (self.h2.table.dataset == "d1-pancreas") & (self.h2.table.outcome == "contradicted")
            ).sum()
        )
        every = on_d1 == self.h2.counts["contradicted"]
        out["h2_contradicted_on_d1"] = f"all {on_d1} on D1" if every else f"{on_d1} of them on D1"
        for dataset, d in SHORT.items():
            mine = self.h2.table[self.h2.table.dataset == dataset]
            out[f"h2_pairs_{d}"] = str(len(mine))
            for outcome in ("supported", "contradicted", "not shown"):
                n = int((mine.outcome == outcome).sum())
                out[f"h2_{outcome.replace(' ', '_')}_{d}"] = str(n)
            h1 = self.h1.table[self.h1.table.dataset == dataset]
            out[f"h1_{d}"] = "holds" if bool(h1.holds.all()) else "does not hold"
            h3 = self.h3.table[self.h3.table.dataset == dataset]
            out[f"h3_smaller_{d}"] = str(int(h3.fm_gap_smaller.sum()))
            out[f"h3_larger_{d}"] = str(int(h3.fm_gap_larger.sum()))
            out[f"h3_rows_{d}"] = str(len(h3))
        return out

    def _cost_facts(self) -> dict[str, str]:
        if self.timing is None:
            raise FileNotFoundError("the release documents need results/timing/timings.parquet")
        t = self.timing
        out = {
            "timing_runs": str(len(t)),
            "timing_total_h": f"{t.hours.sum():.2f}",
            "timing_total_usd": f"{t.usd.sum():.2f}",
            "timing_hardware": self.timing_hardware(),
            "pod_usd_per_hour": f"{(t.usd / t.hours).median():.2f}",
        }
        probe = t[(t.model == "scgpt-probe") & (t.k == "full")]
        low, high = f"{60 * probe.hours.min():.0f}", f"{60 * probe.hours.max():.0f}"
        out["usd_scgpt_probe_min"] = f"{probe.usd.min():.2f}"
        out["usd_scgpt_probe_max"] = f"{probe.usd.max():.2f}"
        out["minutes_scgpt_probe"] = f"about {low}" if low == high else f"{low} to {high}"
        fm = t[t.model.isin(FM_ALL)]
        out["usd_fm_min"], out["usd_fm_max"] = f"{fm.usd.min():.2f}", f"{fm.usd.max():.2f}"
        for _, r in t.iterrows():
            name = f"{SHORT[r.dataset]}_{_key(r.model)}"
            out[f"h_{name}"] = f"{r.hours:.3f}"
            out[f"usd_{name}"] = f"{r.usd:.2f}"
        return out

    def _run_facts(self) -> dict[str, str]:
        runs = self.summary.drop_duplicates("run_id")
        family = runs.model.map(
            lambda m: (
                "scgpt"
                if m.startswith("scgpt")
                else "geneformer"
                if m.startswith("gene")
                else "baseline"
            )
        )
        m = self.meta
        return {
            "runs_total": f"{len(runs):,}",
            "runs_baseline": f"{int((family == 'baseline').sum()):,}",
            "runs_scgpt": f"{int((family == 'scgpt').sum()):,}",
            "runs_geneformer": f"{int((family == 'geneformer').sum()):,}",
            "n_seeds": str(runs.seed.nunique()),
            "n_resamples": f"{m['n_resamples']:,}",
            "confidence_pct": f"{int(m['confidence'] * 100)}%",
        }

    def _sensitivity_facts(self) -> dict[str, str]:
        """Follow-up (d): each probe minus logistic regression under the two D3 variants."""
        out = {}
        d = self.t["followup_d"]
        for _, r in d[d.model != "lr"].iterrows():
            variant = "main" if r.variant.startswith("main") else r.variant
            out[f"sens_d3_{variant}_{_key(r.model)}"] = signed(r["diff"], r.diff_low, r.diff_high)
        return out

    def _data_facts(self) -> dict[str, str]:
        """What the data build recorded in data/manifest.json."""
        out = {}
        for dataset, d in SHORT.items():
            record = self.manifest[dataset]
            groups = record["count_groups"]
            kept = [g for g in groups if not g["action"].startswith("dropped")]
            nonzero = sum(g["n_nonzero"] for g in kept)
            to_zero = sum(g["rounded_to_zero_share"] * g["n_nonzero"] for g in kept)
            fractional = sum(g["noninteger_share"] * g["n_nonzero"] for g in kept)
            out[f"noninteger_pct_{d}"] = f"{100 * fractional / nonzero:.1f}%"
            out[f"n_genes_{d}"] = f"{record['n_genes']:,}"
            out[f"rounded_to_zero_pct_{d}"] = f"{100 * to_zero / nonzero:.1f}%"
            out[f"count_groups_rounded_{d}"] = str(sum(g["action"] == "rounded" for g in kept))
            out[f"count_groups_{d}"] = str(len(kept))
        return out

    def _donor_facts(self) -> dict[str, str]:
        """The D3 donor-level sensitivity analysis (post-hoc; report/donor.py).

        Raises:
            FileNotFoundError: if the analysis has not run.
            ValueError: if a D3 decision changed. The templates' prose (for example
                "foundation models win at every label budget" on D3) was written for the
                outcome that none did, and must be rewritten by hand before release.
        """
        if self.donor is None:
            raise FileNotFoundError("the release documents need results/analysis/donor_d3*")
        if self.donor.n_changed:
            raise ValueError(
                f"{self.donor.n_changed} D3 decisions change under donor-level intervals; "
                "the README, article and card prose must say so before they are generated"
            )
        return self.donor.facts()

    def _repro_facts(self) -> dict[str, str]:
        names = ["commit", "date", "platform", "runs", "file_matches", "file_mismatches"]
        names += ["label_matches", "label_mismatches"]
        if self.repro is None:
            return {f"repro_{name}": "(not run yet)" for name in names}
        runs = pd.DataFrame(self.repro["runs"])
        return {
            "repro_commit": self.repro["commit"][:7],
            "repro_date": self.repro["date"],
            "repro_platform": self.repro["platform"],
            "repro_runs": str(len(runs)),
            "repro_file_matches": str(int(runs.file_match.sum())),
            "repro_file_mismatches": str(int((~runs.file_match).sum())),
            "repro_label_matches": str(int(runs.labels_match.sum())),
            "repro_label_mismatches": str(int((~runs.labels_match).sum())),
        }

    # ---- blocks ---------------------------------------------------------------------
    def cost_pivot(self) -> str:
        """Hours and dollars of one OOD full-data run, one row per model."""
        assert self.timing is not None
        t = self.timing[self.timing.k == "full"]
        rows = []
        for model in (*BASELINES, *FM_ALL):
            entry = {"model": model}
            for dataset, d in SHORT.items():
                r = t[(t.dataset == dataset) & (t.model == model)].iloc[0]
                mark = overlap.mark_for(model, dataset)
                entry[f"{d.upper()} hours"] = f"{r.hours:.3f}"
                entry[f"{d.upper()} USD"] = f"{r.usd:.2f}" + (OVERLAP_SYMBOL[mark] if mark else "")
            rows.append(entry)
        return _md(pd.DataFrame(rows))

    def repro_table(self) -> str:
        if self.repro is None:
            return "_The fresh-clone check has not run yet._"
        runs = pd.DataFrame(self.repro["runs"])

        def cell(r: pd.Series) -> str:
            if r.file_match:
                return "identical file"
            if r.labels_match:
                return f"same labels (probabilities differ by at most {r.max_abs_proba_diff:.1e})"
            return f"differs ({r.n_labels_differ} of {r.n_cells} labels)"

        runs["result"] = [cell(r) for _, r in runs.iterrows()]
        wide = runs.pivot(index="model", columns="k", values="result")
        order = [k for k in ("5", "10", "25", "50", "100", "full") if k in wide.columns]
        wide = wide.reindex(index=[m for m in BASELINES if m in wide.index], columns=order)
        wide = wide.fillna("-").rename(columns=lambda k: f"k={k}")
        return _md(wide.reset_index())

    def repro_steps(self) -> str:
        if self.repro is None:
            return "_The fresh-clone check has not run yet._"
        return _md(pd.DataFrame(self.repro["steps"]))

    def release_blocks(self) -> dict[str, Callable[[], str]]:
        blocks = self.blocks()
        for name in ("cost_pivot", "repro_table", "repro_steps"):
            blocks[name] = getattr(self, name)
        blocks.update(self.stage9.blocks())
        return blocks


def render(template: str, blocks: dict[str, Callable[[], str]], facts: dict[str, str]) -> str:
    """Fill every `{{name}}`; a name that is neither a block nor a fact raises KeyError."""

    def replace(match: object) -> str:
        name = match.group(1)  # type: ignore[attr-defined]
        if name in facts:
            return facts[name]
        if name in blocks:
            return blocks[name]()
        raise KeyError(f"unknown name {{{{{name}}}}} in a release template")

    return PLACEHOLDER.sub(replace, template)


def render_all(release: Release, templates: Path) -> dict[Path, str]:
    blocks, facts = release.release_blocks(), release.facts()
    return {
        out: render((templates / name).read_text(), blocks, facts) for name, out in OUTPUTS.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate README, ARTICLE and WEBSITE_CARD.")
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.parquet"))
    parser.add_argument("--timing", type=Path, default=Path("results/timing/timings.parquet"))
    parser.add_argument("--repro", type=Path, default=Path("docs/repro_check.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--templates", type=Path, default=Path("docs/report"))
    parser.add_argument("--check", action="store_true", help="fail if a file is out of date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    release = Release(
        args.analysis,
        args.summary,
        args.timing,
        Path("docs/figures"),
        args.repro,
        args.manifest,
    )
    stale = []
    for out, text in render_all(release, args.templates).items():
        if args.check:
            if not out.is_file() or out.read_text() != text:
                stale.append(str(out))
        else:
            out.write_text(text)
            logger.info("wrote %s (%d words)", out, len(text.split()))
    if stale:
        sys.exit(f"out of date, run `make release-docs`: {', '.join(stale)}")


if __name__ == "__main__":
    main()
