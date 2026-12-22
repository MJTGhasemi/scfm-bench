"""Blocks and facts of the two additions to the Stage 9 report made after its results
were seen (docs/DECISIONS.md, 2026-12-22): the post-hoc per-technology breakdown
(`eval/stage9_posthoc.py`) and the cost of the UCE and TranscriptFormer embeddings
(`analysis/embedding_cost.py`). Mixed into `report.stage9.Stage9Report`.

The post-hoc tables carry intervals and nothing else: no p-value, no decision symbol.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from scfm_bench.analysis import embedding_cost
from scfm_bench.eval import stage9_posthoc as ph
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.report.stage7 import DET, _md, signed

GROUP_ORDER = ("plate", "droplet", ph.NOT_GROUPED)
TEST_GROUP_ORDER = ("tech", "both", "donor")
TEST_GROUP_NAMES = {"tech": "`tech`", "both": "`both`", "donor": "`donor`"}


def _rank(values: tuple[str, ...], value: str) -> int:
    return values.index(value) if value in values else len(values)


def _span(values: pd.Series) -> str:
    low, high = int(values.min()), int(values.max())
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


class PosthocBlocks:
    """Needs `t` (tables by name), `posthoc` (posthoc_meta.json) and `_label`."""

    t: dict[str, pd.DataFrame]
    posthoc: dict[str, Any]

    def _label(self, model: str, view: str, k: str = t9.FULL) -> str:
        raise NotImplementedError

    # ---- the per-technology breakdown --------------------------------------------------
    def _ph(self, family: str, level: str) -> pd.DataFrame:
        table = self.t[ph.TABLE]
        table = table[(table["family"] == family) & (table["level"] == level)]
        order = table.assign(
            _g=table["test_group"].map(lambda g: _rank(TEST_GROUP_ORDER, g)),
            _p=table["group"].map(lambda g: _rank(GROUP_ORDER, g)),
        )
        return order.sort_values(["_g", "_p", "technology", "fold"], kind="stable")

    def s9_posthoc_technologies(self) -> str:
        rows = []
        for family, level in ((t9.FAMILY_D1, ph.STACKED), (t9.FAMILY_D4, ph.LIBRARY)):
            table = self._ph(family, level)
            full = table[table["k"] == t9.FULL]
            for view in full["view"].drop_duplicates():
                mine = full[full["view"] == view]
                first = mine.iloc[0]
                on_d1 = family == t9.FAMILY_D1
                rows.append(
                    {
                        "test set": "D1-donor, technology group"
                        if on_d1
                        else f"D4 {TEST_GROUP_NAMES[first.test_group]}",
                        "sample": "-" if on_d1 else first["sample"],
                        "technology": first.technology,
                        "group": first.group,
                        "cells": f"{int(first.n_cells):,}",
                        "classes scored": int(first.n_classes),
                        "B1 macro-F1, full data": f"{first.b1:.3f}",
                        "probe minus B1, full data: lowest to highest of the four probes": (
                            f"{mine['diff'].min():+.3f} to {mine['diff'].max():+.3f}"
                        ),
                    }
                )
        return _md(pd.DataFrame(rows))

    def _ph_budgets(self, family: str, level: str, lead: tuple[str, ...]) -> str:
        table = self._ph(family, level)
        tech_view = t9.D1_TECH if family == t9.FAMILY_D1 else t9.D4_TECH
        rows = []
        for view in table["view"].drop_duplicates():
            for model in t9.PROBES:
                mine = table[(table["view"] == view) & (table["model"] == model)]
                first = mine.iloc[0]
                entry = {name: first[name] for name in lead}
                entry["probe"] = self._label(model, tech_view)
                for k in t9.KS:
                    r = mine[mine["k"] == k].iloc[0]
                    mark = DET if r.deterministic else ""
                    entry[f"k={k}"] = signed(r["diff"], r.diff_low, r.diff_high) + mark
                rows.append(entry)
        return _md(pd.DataFrame(rows))

    def s9_posthoc_d1(self) -> str:
        return self._ph_budgets(t9.FAMILY_D1, ph.STACKED, ("technology", "group"))

    def s9_posthoc_d4(self) -> str:
        lead = ("test_group", "sample", "technology", "group")
        return self._ph_budgets(t9.FAMILY_D4, ph.LIBRARY, lead).replace("test_group", "test group")

    def s9_posthoc_d1_folds(self) -> str:
        """Per fold at full data: point values only (the same cells in every fold)."""
        table = self._ph(t9.FAMILY_D1, ph.FOLD)
        table = table[table["k"] == t9.FULL]
        rows = []
        for technology in table["technology"].drop_duplicates():
            for model in t9.PROBES:
                mine = table[(table["technology"] == technology) & (table["model"] == model)]
                by_fold = mine.set_index("fold")["diff"]
                rows.append(
                    {
                        "technology": technology,
                        "probe": self._label(model, t9.D1_TECH),
                        "probe minus B1 per fold (folds 1 to 4)": ", ".join(
                            f"{by_fold[f]:+.3f}" for f in t9.FOLDS
                        ),
                    }
                )
        return _md(pd.DataFrame(rows))

    # ---- the cost of the embeddings ----------------------------------------------------
    def s9_embedding_cost(self) -> str:
        cost = self.t[embedding_cost.TABLE]
        rows = []
        for model in cost["model"].drop_duplicates():
            mine = cost[cost["model"] == model]
            total = pd.DataFrame(
                [
                    {
                        "dataset": "all four",
                        "cells": mine["cells"].sum(),
                        "dim": mine["dim"].iloc[0],
                        "embed_seconds": mine["embed_seconds"].sum(),
                        "step_seconds": mine["step_seconds"].sum(),
                        "usd": mine["usd"].sum(),
                        "shared_pod": None,
                    }
                ]
            )
            for r in pd.concat([mine, total]).to_dict("records"):
                shared = r["shared_pod"]
                rows.append(
                    {
                        "model": model,
                        "dataset": r["dataset"],
                        "cells": f"{int(r['cells']):,}",
                        "embedding size": int(r["dim"]),
                        "embedding time, s": f"{r['embed_seconds']:,.0f}",
                        "cells per second": f"{r['cells'] / r['embed_seconds']:.1f}",
                        "minutes per 10,000 cells": (
                            f"{r['embed_seconds'] / 60 / r['cells'] * 10_000:.1f}"
                        ),
                        "pipeline step, s": f"{r['step_seconds']:,.0f}",
                        "USD": f"{r['usd']:.2f}",
                        "head grid on the pod during the step": (
                            "-" if shared is None else "yes" if shared else "no"
                        ),
                    }
                )
        return _md(pd.DataFrame(rows))

    def posthoc_facts(self) -> dict[str, str]:
        m = self.posthoc
        table = self.t[ph.TABLE]
        d4 = table[table["family"] == t9.FAMILY_D4].drop_duplicates("view")
        cost = self.t[embedding_cost.TABLE]
        out = {
            "s9_det_mark": DET,
            "s9_ph_git_sha": str(m.get("git_sha", "unknown"))[:7],
            "s9_ph_views": str(m["views"]),
            "s9_ph_differences": f"{m['differences']:,}",
            "s9_ph_stage9_rows": f"{m['stage9_check']['rows_compared']:,}",
            "s9_ph_summary_values": f"{m['summary_check']['values_compared']:,}",
            "s9_cost_hourly_usd": f"{cost['hourly_usd'].iloc[0]:.2f}",
            "s9_cost_usd_total": f"{cost['usd'].sum():.2f}",
            "s9_cost_hours_total": f"{cost['step_seconds'].sum() / 3600:.2f}",
        }
        for group in ("plate", "droplet"):
            mine = d4[d4["group"] == group]
            if len(mine):
                out[f"s9_ph_{group}_cells"] = _span(mine["n_cells"])
                out[f"s9_ph_{group}_classes"] = _span(mine["n_classes"])
            else:
                out[f"s9_ph_{group}_cells"] = out[f"s9_ph_{group}_classes"] = "none"
        for model in cost["model"].drop_duplicates():
            mine = cost[cost["model"] == model]
            key = model.lower()
            out[f"s9_cost_usd_{key}"] = f"{mine['usd'].sum():.2f}"
            out[f"s9_cost_hours_{key}"] = f"{mine['step_seconds'].sum() / 3600:.2f}"
        return out
