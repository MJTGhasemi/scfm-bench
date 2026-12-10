"""Tables and sentences of the D3 donor-level sensitivity analysis (post-hoc; 2026-12-10).

Reads `results/analysis/donor_d3.parquet`, `donor_d3_h1.parquet` and `donor_d3_meta.json`,
written by `eval/donor_sensitivity.py`. No label is read here. Every sentence is built
from the tables, so it says what the analysis found whichever way it came out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_bench.report import overlap

OVERLAP_SYMBOL = {overlap.PRESENT: "§", overlap.NOT_FOUND: "¶"}
K_ORDER = ("5", "10", "25", "50", "100", "full")


def _interval(low: float, high: float) -> str:
    return f"[{low:+.3f}, {high:+.3f}]"


def _label(model: str, dataset: str) -> str:
    mark = overlap.mark_for(model, dataset)
    return model + (OVERLAP_SYMBOL[mark] if mark else "")


def _md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.to_numpy()]
    return "\n".join(lines)


@dataclass(frozen=True)
class DonorSensitivity:
    primary: pd.DataFrame
    h1: pd.DataFrame
    meta: dict[str, Any]

    @classmethod
    def load(cls, analysis: Path) -> DonorSensitivity | None:
        """The analysis's outputs, or None if it has not run."""
        paths = [analysis / n for n in ("donor_d3.parquet", "donor_d3_h1.parquet")]
        meta = analysis / "donor_d3_meta.json"
        if not all(p.is_file() for p in [*paths, meta]):
            return None
        primary = pd.read_parquet(paths[0])
        primary["k"] = pd.Categorical(primary["k"], categories=K_ORDER, ordered=True)
        primary = primary.sort_values(["k", "model"], kind="stable").reset_index(drop=True)
        return cls(primary, pd.read_parquet(paths[1]), json.loads(meta.read_text()))

    # ---- numbers ----------------------------------------------------------------------
    @property
    def dataset(self) -> str:
        return str(self.meta["dataset"])

    @property
    def n_changed(self) -> int:
        return int(self.primary["changed"].sum())

    @property
    def width_ratio(self) -> pd.Series:
        """Donor-level interval width over cell-level interval width, per comparison."""
        p = self.primary
        ratio: pd.Series = (p["donor_high"] - p["donor_low"]) / (p["diff_high"] - p["diff_low"])
        return ratio

    def h1_holds(self, column: str) -> bool:
        """The H1 rule on D3: every comparator's upper bound within the margin."""
        return bool(self.h1[column].all())

    # ---- blocks -----------------------------------------------------------------------
    def table(self) -> str:
        """The 24 comparisons: main (cell-level) and donor-level intervals and decisions."""
        p = self.primary
        frame = pd.DataFrame(
            {
                "k": p["k"].astype(str),
                "model": [_label(m, self.dataset) for m in p["model"]],
                "FM minus B1": p["diff"].map(lambda v: f"{v:+.3f}"),
                "main interval (cells)": [
                    _interval(a, b) for a, b in zip(p["diff_low"], p["diff_high"], strict=True)
                ],
                "main decision": p["decision"],
                "donor-level interval": [
                    _interval(a, b) for a, b in zip(p["donor_low"], p["donor_high"], strict=True)
                ],
                "donor-level decision": p["donor_decision"],
                "changed": p["changed"].map({True: "yes", False: "no"}),
            }
        )
        return _md(frame)

    def h1_table(self) -> str:
        h = self.h1
        frame = pd.DataFrame(
            {
                "comparator": [_label(m, self.dataset) for m in h["model"]],
                "role": h["role"],
                "FM minus B1": h["diff"].map(lambda v: f"{v:+.3f}"),
                "main interval (cells)": [
                    _interval(a, b) for a, b in zip(h["diff_low"], h["diff_high"], strict=True)
                ],
                "donor-level interval": [
                    _interval(a, b) for a, b in zip(h["donor_low"], h["donor_high"], strict=True)
                ],
            }
        )
        return _md(frame)

    def design(self) -> str:
        cells = self.meta["test_cells_per_donor"]
        return (
            f"The D3 OOD test set has {len(cells)} donors, with {min(cells.values()):,} to "
            f"{max(cells.values()):,} test cells each ({self.meta['n_test_cells']:,} in all). "
            f"{self.meta['n_resamples']:,} replicates, "
            f"{int(self.meta['confidence'] * 100)}% percentile intervals, Holm at "
            f"{self.meta['alpha']} over the {len(self.primary)} tests."
        )

    def outcome(self) -> str:
        """What changed, in words, for whichever result the analysis gave."""
        p, n = self.primary, len(self.primary)
        if self.n_changed == 0:
            counts = p["donor_decision"].value_counts()
            kinds = ", ".join(f'{c} "{d}"' for d, c in counts.items())
            first = f"None of the {n} decisions changes under donor-level intervals ({kinds})."
        else:
            changed = p[p["changed"]]
            items = "; ".join(
                f'{_label(str(m), self.dataset)} at k={k}: "{a}" becomes "{b}"'
                for m, k, a, b in zip(
                    changed["model"],
                    changed["k"],
                    changed["decision"],
                    changed["donor_decision"],
                    strict=True,
                )
            )
            first = f"{self.n_changed} of the {n} decisions change under donor-level intervals: "
            first += items + "."
        ratio = self.width_ratio
        second = (
            f"The donor-level intervals are {ratio.min():.1f} to {ratio.max():.1f} times as "
            f"wide as the cell-level ones (median {ratio.median():.1f})."
        )
        main, donor = self.h1_holds("within_margin"), self.h1_holds("donor_within_margin")
        word = {True: "holds", False: "does not hold"}
        if main == donor:
            third = f"H1 on D3 is unchanged: it {word[main]} with either interval."
        else:
            third = f"H1 on D3 changes: it {word[main]} with cell-level intervals and "
            third += f"{word[donor]} with donor-level intervals."
        return " ".join([first, second, third])

    def single_sample(self, dataset: str) -> str:
        """How many donors a dataset's OOD test set has, in words.

        One value of the donor column is reported as one sample: the column does not say
        more than that about D2's test sample.
        """
        donors = self.meta["ood_test_donors"][dataset]
        cells = self.meta["ood_test_cells"][dataset]
        unit = "a single sample" if donors == 1 else f"{donors} donors"
        return f"{unit} ({cells:,} cells)"

    # ---- single facts for the release documents ---------------------------------------
    def facts(self) -> dict[str, str]:
        p, ratio = self.primary, self.width_ratio
        cells = self.meta["test_cells_per_donor"]
        out = {
            "donor_n_d3": str(len(cells)),
            "donor_changed_d3": str(self.n_changed),
            "donor_outcome_d3": self.outcome(),
            # The decisions alone, for places with a word limit.
            "donor_decisions_d3": (
                f"None of the {len(p)} decisions changes."
                if self.n_changed == 0
                else self.outcome().split(". ")[0] + "."
            ),
            "donor_width_min": f"{ratio.min():.1f}",
            "donor_width_max": f"{ratio.max():.1f}",
            "donor_width_median": f"{ratio.median():.1f}",
            "donor_d2_test": self.single_sample("d2-immune"),
        }
        for model, k, low, high in zip(
            p["model"], p["k"], p["donor_low"], p["donor_high"], strict=True
        ):
            name = f"d3_{k}_{str(model).replace('-', '_')}"
            out[f"donorint_{name}"] = _interval(float(low), float(high))
        return out
