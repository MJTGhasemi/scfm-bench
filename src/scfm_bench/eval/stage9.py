"""The Stage 9 analysis from saved predictions (docs/PLAN_STAGE9.md, sections 4, 7 and 8).

Usage: python -m scfm_bench.eval.stage9 --config configs/stage9_analysis.yaml [--jobs n]

Every number is computed from saved predictions read through `eval/score.py`'s `load_run`
(which checks each file against the hash in its `run.json`); test labels are read nowhere
else. Which test group, technology or donor a test cell belongs to comes from the frozen
split files and the dataset's `obs`, by barcode, through `eval/score.py` as well.

The test-set views are built here (`eval/views.py` scores them), the comparisons are in
`eval/stage9_tables.py`, and the verdicts on E1 to E3 in `analysis/stage9_verdicts.py`.
The outputs are small tables under the config's `out_dir`; the report is written from
them without reading any label.

Intervals are the Stage 7 two-level bootstrap (seeds and test cells), 10,000 replicates,
generator seed 20261219 with streams of its own: one cell stream per view and one seed
stream per family of runs, each derived from its name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field, ValidationError

from scfm_bench.analysis import stage9_verdicts
from scfm_bench.config import ConfigError, Strict, read_yaml_mapping
from scfm_bench.data.schema import BATCH_COL, DONOR_COL
from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.eval import views as vw
from scfm_bench.eval.score import RunPredictions, load_groups, load_run, load_test_groups
from scfm_bench.eval.stage7 import index_runs
from scfm_bench.eval.summary import SCOPE_GROUP, SCOPE_TEST, SCOPE_TEST_GROUP, read_summary
from scfm_bench.provenance import git_state

logger = logging.getLogger(__name__)

FOLD_DATASETS = tuple(f"d1-donor-f{f}" for f in t9.FOLDS)
D4_DATASET = "d4-pbmc"
SEEDS = (0, 1, 2, 3, 4)
ROWS_PER_TASK = 4
SUMMARY_TOLERANCE = 1e-9


class Stage9Config(Strict):
    """`configs/stage9_analysis.yaml`. Paths are relative to the repo root."""

    runs_dir: Path
    out_dir: Path
    summary_path: Path
    n_resamples: int = Field(gt=0)
    seed: int
    # Per-fold, per-technology and per-library scores average over the classes with at
    # least this many test cells there (plan section 3; the v1.0 rule).
    secondary_min_test_cells_per_class: int = Field(ge=1)
    # The coarse-label sensitivity on D4: label -> merged label.
    coarse_labels: dict[str, str]


def load_config(path: Path) -> Stage9Config:
    """Load and validate the analysis config.

    Raises:
        ConfigError: if the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        return Stage9Config.model_validate(read_yaml_mapping(path))
    except ValidationError as exc:
        raise ConfigError(f"{path} failed validation:\n{exc}") from exc


def stream_of(name: str) -> int:
    """A bootstrap stream derived from a name (the first four bytes of its SHA-256)."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")


@dataclass(frozen=True)
class View:
    """A test-set view: for each part, which run of the family and which of its cells.

    `parts` holds (position of the dataset in the family, barcode -> unit).
    """

    name: str
    parts: tuple[tuple[int, Mapping[str, int]], ...]
    n_units: int
    min_cells: int
    clusters: vw.IntArray | None = None
    merge: Mapping[str, str] | None = None
    classes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Family:
    """Runs that are analysed together and share a seed draw.

    `rows` holds (model, budget, seeds): the rows the plan expects of this family.
    """

    name: str
    datasets: tuple[str, ...]
    views: tuple[View, ...]
    rows: tuple[tuple[str, str, tuple[int, ...]], ...]


def _units(barcodes: Sequence[str]) -> dict[str, int]:
    return {barcode: i for i, barcode in enumerate(sorted(barcodes))}


def _codes(values: Sequence[str]) -> vw.IntArray:
    names = sorted(set(values))
    return np.array([names.index(v) for v in values], dtype=np.int64)


def parts_of(view: View, runs: Sequence[RunPredictions]) -> list[vw.Part]:
    """The parts of one unit run (`runs`: one per dataset of the family) in `view`.

    Raises:
        ValueError: if a run lacks a cell of the view.
    """
    parts = []
    for position, units in view.parts:
        run = runs[position]
        found = [(i, units[b]) for i, b in enumerate(run.barcodes) if b in units]
        if len(found) != len(units):
            raise ValueError(
                f"run {run.record.run_id} holds {len(found)} of the {len(units)} cells of "
                f"view {view.name}"
            )
        cells = np.array([i for i, _ in found], dtype=np.int64)
        labels = np.asarray(run.labels, dtype=object)
        parts.append(
            vw.Part(
                units=np.array([u for _, u in found], dtype=np.int64),
                true=vw.merged(labels[run.y_true[cells]].tolist(), view.merge),
                pred=vw.merged(labels[run.y_pred[cells]].tolist(), view.merge),
            )
        )
    return parts


def _with_classes(views: Sequence[View], reference: Sequence[RunPredictions]) -> tuple[View, ...]:
    """Each view with its classes, from the true labels saved by the reference runs.

    A view in which no class has enough test cells is left out, with a warning.
    """
    out = []
    for view in views:
        truth = vw.unit_truth(parts_of(view, reference), view.n_units)
        classes = vw.supported_classes(truth, view.min_cells)
        if not classes:
            logger.warning(
                "no class has %d test cells in %s; not scored", view.min_cells, view.name
            )
            continue
        out.append(replace(view, classes=classes))
    return tuple(out)


def _group_barcodes(run: RunPredictions, expected: set[str]) -> dict[str, list[str]]:
    groups = load_test_groups(run)
    if set(groups) != expected:
        raise ValueError(
            f"{run.record.dataset}: test groups are {sorted(groups)}, expected {sorted(expected)}"
        )
    return {name: [run.barcodes[i] for i in cells] for name, cells in groups.items()}


def _shift_rows() -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    rows = [(m, k, SEEDS) for m in (*t9.BASELINES, *t9.PROBES, *t9.KNN) for k in t9.KS]
    return (*rows, (t9.FT, t9.FULL, SEEDS), (t9.B0, t9.FULL, (0,)))


def d1_donor_family(
    reference: Sequence[RunPredictions], min_cells: int
) -> tuple[Family, dict[int, str]]:
    """The D1-donor views, and the held-out donor of each fold.

    Raises:
        ValueError: if the folds do not share their technology test cells, two folds hold
            out the same cell, or a fold's donor group holds more than one donor.
    """
    groups = [_group_barcodes(run, {"donor", "tech"}) for run in reference]
    tech = _units(groups[0]["tech"])
    for fold, group in zip(t9.FOLDS, groups, strict=True):
        if set(group["tech"]) != set(tech):
            raise ValueError(f"fold {fold} has other technology test cells than fold 1")
    donor_cells = [cell for group in groups for cell in group["donor"]]
    if len(donor_cells) != len(set(donor_cells)):
        raise ValueError("a cell is in the donor group of two folds")
    pooled = _units(donor_cells)
    fold_donors = {}
    for fold, run, group in zip(t9.FOLDS, reference, groups, strict=True):
        donor_of = dict(zip(run.barcodes, load_groups(run, DONOR_COL), strict=True))
        names = sorted({donor_of[b] for b in group["donor"]})
        if len(names) != 1:
            raise ValueError(f"fold {fold} holds out donors {names}; expected exactly one")
        fold_donors[fold] = names[0]
    batch_of = dict(zip(reference[0].barcodes, load_groups(reference[0], BATCH_COL), strict=True))
    technology = [batch_of[b] for b in sorted(tech)]

    stacked = tuple((i, tech) for i in range(len(t9.FOLDS)))
    views = [
        View(
            t9.D1_DONOR,
            tuple((i, {b: pooled[b] for b in g["donor"]}) for i, g in enumerate(groups)),
            len(pooled),
            1,
        ),
        View(t9.D1_TECH, stacked, len(tech), 1),
        View(t9.D1_TECH_UNITS, stacked, len(tech), 1, clusters=_codes(technology)),
    ]
    for i, (fold, group) in enumerate(zip(t9.FOLDS, groups, strict=True)):
        donor = _units(group["donor"])
        views.append(View(t9.fold_view(fold, "donor"), ((i, donor),), len(donor), min_cells))
        views.append(View(t9.fold_view(fold, "tech"), ((i, tech),), len(tech), min_cells))
    for name in sorted(set(technology)):
        cells = _units([b for b in tech if batch_of[b] == name])
        parts = tuple((i, cells) for i in range(len(t9.FOLDS)))
        views.append(View(f"{t9.D1_TECH}/{name}", parts, len(cells), min_cells))
    family = Family(t9.FAMILY_D1, FOLD_DATASETS, _with_classes(views, reference), _shift_rows())
    return family, fold_donors


def d4_family(reference: RunPredictions, min_cells: int, coarse: Mapping[str, str]) -> Family:
    """The D4 views: its three test groups, each library, the technology-level twin of
    `tech`, and the three groups again with coarse labels.

    Raises:
        ValueError: if a label of `coarse` is not a true label of D4's test cells.
    """
    groups = {
        name: _units(cells)
        for name, cells in _group_barcodes(reference, {"tech", "donor", "both"}).items()
    }
    unknown = sorted(set(coarse) - {reference.labels[i] for i in set(reference.y_true.tolist())})
    if unknown:
        raise ValueError(f"coarse_labels names labels that D4's test cells do not have: {unknown}")
    batch_of = dict(zip(reference.barcodes, load_groups(reference, BATCH_COL), strict=True))
    by_group = {
        t9.D4_TECH: groups["tech"],
        t9.D4_DONOR: groups["donor"],
        t9.D4_BOTH: groups["both"],
    }
    views = [View(name, ((0, units),), len(units), 1) for name, units in by_group.items()]
    tech = groups["tech"]
    library = [batch_of[b] for b in sorted(tech)]
    views.append(View(t9.D4_TECH_UNITS, ((0, tech),), len(tech), 1, clusters=_codes(library)))
    for name in sorted(set(batch_of.values())):
        cells = _units([b for b, value in batch_of.items() if value == name])
        views.append(View(f"{D4_DATASET}/library/{name}", ((0, cells),), len(cells), min_cells))
    views += [
        View(name + t9.COARSE, ((0, units),), len(units), 1, merge=dict(coarse))
        for name, units in by_group.items()
    ]
    return Family(t9.FAMILY_D4, (D4_DATASET,), _with_classes(views, [reference]), _shift_rows())


def v1_family(dataset: str, reference: RunPredictions) -> Family:
    """A v1.0 OOD test set, for the new models and the baselines; D3 also by donor."""
    units = _units(reference.barcodes)
    views = [View(t9.v1_view(dataset), ((0, units),), len(units), 1)]
    if dataset == t9.D3:
        donor_of = dict(zip(reference.barcodes, load_groups(reference, DONOR_COL), strict=True))
        donors = _codes([donor_of[b] for b in sorted(units)])
        views.append(View(t9.D3_DONOR_UNITS, ((0, units),), len(units), 1, clusters=donors))
    models = (*t9.BASELINES, *t9.NEW_PROBES, *t9.NEW_KNN)
    rows = tuple((m, k, SEEDS) for m in models for k in t9.KS)
    return Family(dataset, (dataset,), _with_classes(views, [reference]), rows)


def run_dirs_of(
    index: pd.DataFrame, datasets: Sequence[str], model: str, k: str, seed: int
) -> tuple[tuple[str, str], ...]:
    """(run directory, predictions hash) of one unit run, one per dataset.

    Raises:
        ValueError: if a dataset has no run, or more than one, at these coordinates.
    """
    out = []
    for dataset in datasets:
        match = index[
            (index["dataset"] == dataset)
            & (index["split"] == "ood")
            & (index["model"] == model)
            & (index["k"] == k)
            & (index["seed"] == seed)
        ]
        if len(match) != 1:
            raise ValueError(
                f"expected one complete OOD run of {model} on {dataset} at k={k}, seed {seed}; "
                f"found {len(match)}. No row is dropped: the analysis stops here."
            )
        out.append((str(match.iloc[0]["run_dir"]), str(match.iloc[0]["sha"])))
    return tuple(out)


@dataclass(frozen=True)
class _Task:
    family: Family
    # (model, budget, per seed: (run directory, predictions hash) per dataset)
    rows: tuple[tuple[str, str, tuple[tuple[tuple[str, str], ...], ...]], ...]
    n_resamples: int
    seed: int


def _work(task: _Task) -> dict[tuple[str, str, str], t9.Row]:
    """The rows of one task on every view of its family."""
    family = task.family
    keys: dict[tuple[str, ...], list[RunPredictions]] = {}
    for _, _, seeds in task.rows:
        for unit_run in seeds:
            key = tuple(sha for _, sha in unit_run)
            if key not in keys:
                keys[key] = [load_run(Path(run_dir)) for run_dir, _ in unit_run]
    order = list(keys)
    draws = hb.seed_draws(task.n_resamples, task.seed, stream_of(f"seeds:{family.name}"))
    out: dict[tuple[str, str, str], t9.Row] = {}
    for view in family.views:
        replicates = vw.view_replicates(
            [parts_of(view, keys[key]) for key in order],
            view.n_units,
            view.classes,
            n_resamples=task.n_resamples,
            seed=task.seed,
            stream=stream_of(f"cells:{view.name}"),
            clusters=view.clusters,
        )
        by_key = dict(zip(order, replicates, strict=True))
        for model, k, seeds in task.rows:
            row_keys = [tuple(sha for _, sha in unit_run) for unit_run in seeds]
            point, reps = hb.row_replicates([by_key[key] for key in row_keys], draws)
            out[(view.name, model, k)] = t9.Row(
                point=point,
                reps=reps,
                n_seeds=len(row_keys),
                deterministic=len(set(row_keys)) == 1,
            )
    return out


def _reference(index: pd.DataFrame, dataset: str) -> RunPredictions:
    [(run_dir, _)] = run_dirs_of(index, [dataset], t9.B1, t9.FULL, 0)
    return load_run(Path(run_dir))


def build_families(
    index: pd.DataFrame, config: Stage9Config
) -> tuple[list[Family], dict[int, str]]:
    """Every family of the analysis and the held-out donor of each D1-donor fold."""
    min_cells = config.secondary_min_test_cells_per_class
    d1, fold_donors = d1_donor_family([_reference(index, d) for d in FOLD_DATASETS], min_cells)
    d4 = d4_family(_reference(index, D4_DATASET), min_cells, config.coarse_labels)
    v1 = [v1_family(d, _reference(index, d)) for d in t9.V1_DATASETS]
    return [d1, d4, *v1], fold_donors


def compute_rows(
    index: pd.DataFrame, families: Sequence[Family], config: Stage9Config, jobs: int
) -> dict[tuple[str, str, str], t9.Row]:
    """Every row of every family; `jobs` processes (1 computes in this process)."""
    tasks = []
    for family in families:
        rows = [
            (model, k, tuple(run_dirs_of(index, family.datasets, model, k, s) for s in seeds))
            for model, k, seeds in family.rows
        ]
        for start in range(0, len(rows), ROWS_PER_TASK):
            chunk = tuple(rows[start : start + ROWS_PER_TASK])
            tasks.append(_Task(family, chunk, config.n_resamples, config.seed))
    out: dict[tuple[str, str, str], t9.Row] = {}
    if jobs == 1:
        for task in tasks:
            out.update(_work(task))
        return out
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, result in enumerate(pool.map(_work, tasks)):
            out.update(result)
            logger.info("rows: task %d of %d done", i + 1, len(tasks))
    return out


def views_table(families: Sequence[Family]) -> pd.DataFrame:
    """What each view holds: units, predictions per unit run, classes, clusters, streams."""
    records = []
    for family in families:
        for view in family.views:
            records.append(
                {
                    "view": view.name,
                    "family": family.name,
                    "n_units": view.n_units,
                    "n_predictions": sum(len(units) for _, units in view.parts),
                    "n_parts": len(view.parts),
                    "min_cells_per_class": view.min_cells,
                    "n_classes": len(view.classes),
                    "classes": list(view.classes),
                    "n_clusters": 0 if view.clusters is None else int(view.clusters.max()) + 1,
                    "coarse_labels": view.merge is not None,
                    "cell_stream": stream_of(f"cells:{view.name}"),
                    "seed_stream": stream_of(f"seeds:{family.name}"),
                }
            )
    return pd.DataFrame(records)


def summary_check(rows: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    """Compare the seed means with `results/summary.parquet` where both score the same thing.

    That is the D4 test groups (`test_group` scope), the D4 libraries (`group` scope) and
    the v1.0 OOD test sets (`test` scope). The pooled and stacked D1-donor views have no
    summary row.

    Raises:
        ValueError: if a row has no summary rows, or a seed mean differs.
    """
    summary = summary[summary["split"] == "ood"]
    keyed = summary.assign(
        k=summary["k"].map(lambda v: t9.FULL if pd.isna(v) else str(int(v))),
        group=summary["group"].fillna(""),
    )
    grouped = keyed.groupby(["dataset", "scope", "group", "model", "k"])["macro_f1"].mean()
    mean = {key: float(value) for key, value in zip(grouped.index, grouped.to_numpy(), strict=True)}
    compared, worst = 0, 0.0
    values = rows["macro_f1"].to_numpy(dtype=np.float64).tolist()
    for view, model, k, value in zip(rows["view"], rows["model"], rows["k"], values, strict=True):
        dataset, _, rest = str(view).partition("/")
        if "@" in view or "#" in view or dataset == t9.FAMILY_D1:
            continue
        if dataset == D4_DATASET and rest.startswith("library/"):
            key = (dataset, SCOPE_GROUP, rest.removeprefix("library/"), model, k)
        elif dataset == D4_DATASET:
            key = (dataset, SCOPE_TEST_GROUP, rest, model, k)
        else:
            key = (dataset, SCOPE_TEST, "", model, k)
        if key not in mean:
            raise ValueError(f"{view} {model} k={k}: no summary row at {key}")
        worst = max(worst, abs(mean[key] - value))
        compared += 1
    if worst > SUMMARY_TOLERANCE:
        raise ValueError(f"seed means differ from the summary by up to {worst:.3g}")
    return {"rows_compared": compared, "largest_difference": worst}


def analyse(
    config: Stage9Config, jobs: int, *, check_summary: bool = True
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """The tables of the analysis and its metadata, from the runs under `config.runs_dir`."""
    index = index_runs(config.runs_dir)
    families, fold_donors = build_families(index, config)
    rows = compute_rows(index, families, config, jobs)
    contrast = t9.contrast_table(rows)
    new_models = t9.new_model_table(rows)
    tables = {
        "views": views_table(families),
        "rows": t9.rows_table(rows),
        "primary": t9.primary_table(rows),
        "new_models": new_models,
        "contrast": contrast,
        "by_donor": t9.by_donor_table(rows, fold_donors),
        "secondary": t9.secondary_table(rows),
        "exploratory": t9.exploratory_table(rows),
    }
    meta: dict[str, Any] = {
        "n_resamples": config.n_resamples,
        "seed": config.seed,
        "confidence": t9.CONFIDENCE,
        "alpha": t9.ALPHA,
        "secondary_min_test_cells_per_class": config.secondary_min_test_cells_per_class,
        "coarse_labels": dict(config.coarse_labels),
        "fold_donors": {str(f): d for f, d in fold_donors.items()},
        "rows": len(rows),
        "unit_runs": sum(len(seeds) for family in families for _, _, seeds in family.rows),
        "verdicts": stage9_verdicts.verdicts(contrast, new_models),
    }
    if check_summary:
        meta["summary_check"] = summary_check(tables["rows"], read_summary(config.summary_path))
    return tables, meta


def write_outputs(
    tables: Mapping[str, pd.DataFrame], meta: Mapping[str, Any], out_dir: Path
) -> None:
    """Write each table as `<name>.parquet` and the metadata as `meta.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The Stage 9 analysis from saved predictions.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    git_sha, git_dirty = git_state()
    if git_dirty is not False:
        raise SystemExit(
            "the Stage 9 analysis runs from committed code only: the working tree has "
            "uncommitted changes to tracked files (or is not a git checkout)"
        )
    tables, meta = analyse(config, args.jobs)
    write_outputs(tables, {**meta, "git_sha": git_sha}, config.out_dir)
    logger.info("wrote %s to %s", ", ".join(sorted(tables)), config.out_dir)
    for name in ("E1", "E2", "E3"):
        logger.info("%s: %s", name, "holds" if meta["verdicts"][name]["holds"] else "does not hold")


if __name__ == "__main__":
    main()
