"""How many logistic regression fits stopped at their iteration cap, from `run.json` files.

Usage: python -m scfm_bench.report.convergence --runs results/runs

A full-data run records every grid candidate it fitted (`selection`); a few-shot run
records the one fit it made (`fit_info.selected_fit`). Runs written before convergence was
recorded are counted separately.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_bench.eval.summary import discover_runs
from scfm_bench.provenance import RunRecord
from scfm_bench.report.tables import to_markdown
from scfm_bench.runner import RUN_RECORD_FILE

CAP_KEY = "hit_iteration_cap"


def _fits(record: RunRecord) -> list[dict[str, Any]]:
    """The recorded fits of a run that carry convergence facts."""
    fits = [row for row in record.selection or [] if CAP_KEY in row]
    selected = record.fit_info.get("selected_fit")
    if not fits and isinstance(selected, dict) and CAP_KEY in selected:
        fits = [selected]
    return fits


def _row(
    record: RunRecord, fit: dict[str, Any], *, fits: int, at_cap: int, selected: int
) -> dict[str, Any]:
    return {
        "dataset": record.dataset,
        "model": record.model,
        "training data": "full" if record.k is None else "few-shot",
        "solver": fit["solver"],
        "iteration cap": fit["max_iter"],
        "fits": fits,
        "fits at the cap": at_cap,
        "runs whose selected fit is at the cap": selected,
    }


def convergence_table(runs_dir: Path) -> pd.DataFrame:
    """Per dataset, model, data budget and solver: fits made and fits that hit the cap.

    `fits` counts every recorded fit (each grid candidate of a full-data run, the single
    fit of a few-shot run). The last column counts runs whose predictions come from a fit
    that stopped at the cap.
    """
    records = []
    for run_dir in discover_runs(runs_dir):
        record = RunRecord.model_validate_json((run_dir / RUN_RECORD_FILE).read_text())
        for fit in _fits(record):
            records.append(_row(record, fit, fits=1, at_cap=int(fit[CAP_KEY]), selected=0))
        selected = record.fit_info.get("selected_fit")
        if isinstance(selected, dict) and selected.get(CAP_KEY):
            records.append(_row(record, selected, fits=0, at_cap=0, selected=1))
    if not records:
        return pd.DataFrame()
    keys = ["dataset", "model", "training data", "solver", "iteration cap"]
    return pd.DataFrame.from_records(records).groupby(keys, sort=True).sum().reset_index()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count fits that hit the iteration cap.")
    parser.add_argument("--runs", type=Path, required=True, help="results/runs")
    args = parser.parse_args(argv)
    table = convergence_table(args.runs)
    sys.stdout.write(
        "## Logistic regression fits that stopped at the iteration cap\n\n"
        + to_markdown(table)
        + "\n"
    )


if __name__ == "__main__":
    main()
