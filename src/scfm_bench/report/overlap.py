"""Pretraining-overlap marks on result tables (MJ, 2026-12-09; docs/DECISIONS.md, Stage 6).

A foundation model whose pretraining corpus contains a dataset's source studies has seen
those cells without labels. Every table marks such results, so no comparison drops the
caveat. The verdicts come from the overlap checks in `scripts/pretraining_overlap/`
(DOI match against the published corpus tables) and are logged in docs/DECISIONS.md.
For scGPT no overlap was found (checked by study, not by cell), so its rows carry no mark.
"""

from __future__ import annotations

import pandas as pd

PRESENT = "source studies present in the pretraining corpus (unlabelled)"
NOT_FOUND = "pretraining corpus: not found, not ruled out"

# Model-name prefix -> dataset -> mark.
MARKS: dict[str, dict[str, str]] = {
    "geneformer": {"d1-pancreas": PRESENT, "d2-immune": NOT_FOUND, "d3-ms": PRESENT},
}


def mark_for(model: str, dataset: str) -> str | None:
    """The overlap mark of a model (bare or already labelled) on a dataset, if any."""
    for prefix, by_dataset in MARKS.items():
        if model.startswith(prefix):
            return by_dataset.get(dataset)
    return None


def flag(table: pd.DataFrame) -> pd.DataFrame:
    """A copy of `table` with the overlap mark appended to each marked `model` label.

    Tables without both a `dataset` and a `model` column are returned unchanged. A label
    that already carries its mark is not marked twice.
    """
    if table.empty or not {"dataset", "model"} <= set(table.columns):
        return table
    out = table.copy()
    labels = []
    for dataset, model in zip(out["dataset"], out["model"], strict=True):
        mark = mark_for(str(model), str(dataset))
        flagged = mark is None or f"[{mark}]" in str(model)
        labels.append(str(model) if flagged else f"{model} [{mark}]")
    out["model"] = labels
    return out
