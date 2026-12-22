"""Post-hoc exploratory analysis of Stage 9: each probe minus B1 per test technology.

Usage: python -m scfm_bench.eval.stage9_posthoc --config configs/stage9_posthoc.yaml [--jobs n]

Not in docs/PLAN_STAGE9.md. The question and the grouping of technologies were chosen after
the Stage 9 results were seen (docs/DECISIONS.md, 2026-12-22). The output is descriptive:
intervals, no p-value, no decision.

It adds nothing to how a score is made. Views, bootstrap streams and rows are those of
`eval/stage9.py` (two-level bootstrap over seeds and test cells, same generator seed), so
a per-technology score here is the one of the Stage 9 analysis; `check_rows` and
`check_summary` stop the run if it is not. New are only the paired differences per
technology at every budget and, for D1-donor, the same per fold (the summary has a row
per fold, none for the stacked score).

Writes `posthoc_by_technology.parquet` and `posthoc_meta.json` next to the Stage 9 tables.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from scfm_bench.config import ConfigError, Strict, read_yaml_mapping
from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval import stage9
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.eval.stage7 import index_runs
from scfm_bench.eval.summary import SCOPE_GROUP, read_summary
from scfm_bench.provenance import git_state

logger = logging.getLogger(__name__)

TABLE = "posthoc_by_technology"
META = "posthoc_meta.json"
NOT_GROUPED = "not grouped"
STACKED, FOLD, LIBRARY = "stacked", "fold", "library"
D1_PREFIX = f"{t9.D1_TECH}/"
D4_PREFIX = f"{stage9.D4_DATASET}/library/"
D4_GROUPS = {t9.D4_TECH: "tech", t9.D4_DONOR: "donor", t9.D4_BOTH: "both"}
TOLERANCE = 1e-9


class PosthocConfig(Strict):
    """`configs/stage9_posthoc.yaml`."""

    analysis: Path
    groups: dict[str, str]


def load_config(path: Path) -> PosthocConfig:
    """Load and validate the config.

    Raises:
        ConfigError: if the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        return PosthocConfig.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc


def fold_tech_view(fold: int, technology: str) -> str:
    return f"d1-donor/f{fold}/tech/{technology}"


def restrict(families: Sequence[stage9.Family]) -> tuple[list[stage9.Family], pd.DataFrame]:
    """The D1-donor and D4 families cut down to per-technology views and to B1 and the
    probes, and what each view is (level, technology, sample, test group, cells, classes).

    The per-fold views of D1-donor hold the cells and classes of the stacked view of
    their technology and the predictions of one fold.
    """
    by_name = {family.name: family for family in families}
    rows = tuple((m, k, stage9.SEEDS) for m in (t9.B1, *t9.PROBES) for k in t9.KS)
    info: list[dict[str, Any]] = []

    def describe(view: stage9.View, **fields: Any) -> None:
        base = {"fold": 0, "sample": "", "test_group": "tech"}
        info.append(
            {
                "view": view.name,
                **base,
                **fields,
                "n_cells": view.n_units,
                "n_classes": len(view.classes),
            }
        )

    d1 = by_name[t9.FAMILY_D1]
    d1_views: list[stage9.View] = []
    for view in d1.views:
        if not view.name.startswith(D1_PREFIX):
            continue
        technology = view.name.removeprefix(D1_PREFIX)
        d1_views.append(view)
        describe(view, family=d1.name, level=STACKED, technology=technology)
        for fold, part in zip(t9.FOLDS, view.parts, strict=True):
            per_fold = replace(view, name=fold_tech_view(fold, technology), parts=(part,))
            d1_views.append(per_fold)
            describe(per_fold, family=d1.name, level=FOLD, technology=technology, fold=fold)

    d4 = by_name[t9.FAMILY_D4]
    members = {
        group: set(view.parts[0][1]) for view in d4.views if (group := D4_GROUPS.get(view.name))
    }
    d4_views = [view for view in d4.views if view.name.startswith(D4_PREFIX)]
    for view in d4_views:
        sample, _, technology = view.name.removeprefix(D4_PREFIX).partition("-")
        cells = set(view.parts[0][1])
        [group] = [g for g, barcodes in members.items() if cells <= barcodes]
        describe(
            view,
            family=d4.name,
            level=LIBRARY,
            technology=technology,
            sample=sample,
            test_group=group,
        )
    cut = [
        replace(d1, views=tuple(d1_views), rows=rows),
        replace(d4, views=tuple(d4_views), rows=rows),
    ]
    return cut, pd.DataFrame(info)


def differences(rows: t9.Rows, info: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """Each probe minus B1 on every view of `info` at every budget: an interval, no p-value."""
    records = []
    for view in info.to_dict("records"):
        for model in t9.PROBES:
            for k in t9.KS:
                name = str(view["view"])
                b1, probe = rows[(name, t9.B1, k)], rows[(name, model, k)]
                point, reps = t9.minus(rows, name, model, t9.B1, k)
                e = hb.interval(point, reps, t9.CONFIDENCE)
                records.append(
                    {
                        **view,
                        "group": groups.get(str(view["technology"]), NOT_GROUPED),
                        "model": model,
                        "k": k,
                        "b1": b1.point,
                        "probe": probe.point,
                        "diff": e.estimate,
                        "diff_low": e.low,
                        "diff_high": e.high,
                        # Both rows made identical predictions in every seed: the interval
                        # comes from resampling test cells only.
                        "deterministic": b1.deterministic and probe.deterministic,
                    }
                )
    return pd.DataFrame(records)


def check_rows(rows: t9.Rows, stage9_rows: pd.DataFrame) -> dict[str, Any]:
    """Compare every row that the Stage 9 analysis also holds (seed mean and interval).

    Raises:
        ValueError: if a value differs.
    """
    table = t9.rows_table(rows).merge(
        stage9_rows, on=["view", "model", "k"], suffixes=("", "_stage9")
    )
    columns = ("macro_f1", "macro_f1_low", "macro_f1_high")
    worst = max(
        (float((table[c] - table[f"{c}_stage9"]).abs().max()) for c in columns), default=0.0
    )
    if len(table) and worst > TOLERANCE:
        raise ValueError(f"rows differ from the Stage 9 analysis by up to {worst:.3g}")
    return {"rows_compared": len(table), "largest_difference": worst}


def check_summary(table: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    """Compare seed means with the `group` scope of the summary: D4 libraries and, per
    fold, the D1-donor technologies. Stacked scores have no summary row.

    Raises:
        ValueError: if a row has no summary rows, or a seed mean differs.
    """
    summary = summary[(summary["split"] == "ood") & (summary["scope"] == SCOPE_GROUP)]
    keyed = summary.assign(k=summary["k"].map(lambda v: t9.FULL if pd.isna(v) else str(int(v))))
    mean = keyed.groupby(["dataset", "group", "model", "k"])["macro_f1"].mean().to_dict()
    compared, worst = 0, 0.0
    for r in table[table["level"] != STACKED].to_dict("records"):
        if r["level"] == FOLD:
            dataset, group = f"d1-donor-f{r['fold']}", r["technology"]
        else:
            dataset, group = stage9.D4_DATASET, f"{r['sample']}-{r['technology']}"
        for model, value in ((t9.B1, r["b1"]), (r["model"], r["probe"])):
            key = (dataset, group, model, r["k"])
            if key not in mean:
                raise ValueError(f"{r['view']} {model} k={r['k']}: no summary row at {key}")
            worst = max(worst, abs(float(mean[key]) - float(value)))
            compared += 1
    if worst > TOLERANCE:
        raise ValueError(f"seed means differ from the summary by up to {worst:.3g}")
    return {"values_compared": compared, "largest_difference": worst}


def analyse(
    config: stage9.Stage9Config, groups: Mapping[str, str], jobs: int
) -> tuple[pd.DataFrame, t9.Rows]:
    """The table of differences and the rows it was made from."""
    index = index_runs(config.runs_dir)
    families, _ = stage9.build_families(index, config)
    cut, info = restrict(families)
    rows = stage9.compute_rows(index, cut, config, jobs)
    return differences(rows, info, groups), rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 9 post-hoc per-technology breakdown.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    posthoc = load_config(args.config)
    config = stage9.load_config(posthoc.analysis)
    git_sha, git_dirty = git_state()
    if git_dirty is not False:
        raise SystemExit(
            "the post-hoc analysis runs from committed code only: the working tree has "
            "uncommitted changes to tracked files (or is not a git checkout)"
        )
    table, rows = analyse(config, posthoc.groups, args.jobs)
    meta = {
        "post_hoc": True,
        "n_resamples": config.n_resamples,
        "seed": config.seed,
        "confidence": t9.CONFIDENCE,
        "groups": dict(posthoc.groups),
        "views": int(table["view"].nunique()),
        "differences": len(table),
        "nonfinite": int((~np.isfinite(table[["diff", "diff_low", "diff_high"]])).sum().sum()),
        "stage9_check": check_rows(rows, pd.read_parquet(config.out_dir / "rows.parquet")),
        "summary_check": check_summary(table, read_summary(config.summary_path)),
        "git_sha": git_sha,
    }
    table.to_parquet(config.out_dir / f"{TABLE}.parquet", index=False)
    (config.out_dir / META).write_text(json.dumps(meta, indent=2) + "\n")
    logger.info("wrote %s differences on %s views", meta["differences"], meta["views"])


if __name__ == "__main__":
    main()
