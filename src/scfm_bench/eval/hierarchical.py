"""Two-level bootstrap for means over seeds (docs/DECISIONS.md, Stage 7, analysis plan).

A row (dataset, split, k, model) has one run per seed, all on the same test cells. Its
estimate is the mean over seeds of macro-F1 on every test cell. One replicate draws the
seeds with replacement and the test cells with replacement; the replicate statistic is the
mean over the drawn seeds of macro-F1 on the drawn cells.

The cell draws and the seed draws are generated once per test set and once per dataset,
and every run and row uses the same draws, so differences between rows are paired: seed s
of one row goes with seed s of the other (the same few-shot subset), and every run is
scored on the same resampled cells. A row whose seeds all made identical predictions gains
nothing from the seed draw; its interval comes from the cell draw only.

`cluster_weights` is the donor-level variant (docs/DECISIONS.md, 2026-12-10, post-hoc
sensitivity analysis): a replicate draws whole clusters (donors) with replacement and keeps
each drawn cluster's cells together, for test sets whose cells are not independent.

This module computes per-run replicate matrices from predictions (`run_replicates`) and
combines them into row replicates (`row_replicates`); the comparisons are differences of
row replicates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scfm_bench.eval.score import RunPredictions

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_SEEDS = 5


def cell_weights(n: int, replicate: int, seed: int, stream: int) -> IntArray:
    """Multiplicity of each of `n` cells in one resample (n draws with replacement).

    Replicate b of a test set is generated from its own generator ([seed, stream, b]), so
    any worker can produce any replicate, and every run on that test set gets the same
    draw. `stream` separates independent test sets (for example the IID and OOD sides).
    """
    rng = np.random.default_rng([seed, stream, replicate])
    return np.bincount(rng.integers(0, n, size=n, dtype=np.int64), minlength=n)


def cluster_weights(clusters: IntArray, replicate: int, seed: int, stream: int) -> IntArray:
    """Multiplicity of each cell when its cluster, not the cell, is the resampled unit.

    `clusters` holds one code in 0..C-1 per cell, every code present. A replicate draws C
    clusters with replacement; each cell gets the number of times its cluster was drawn,
    so the cells of a cluster always stay together.

    Raises:
        ValueError: if a cluster code is negative or some code below the largest is unused.
    """
    if clusters.size == 0 or clusters.min() < 0:
        raise ValueError("cluster codes must be non-negative and there must be a cell")
    n_clusters = int(clusters.max()) + 1
    if np.unique(clusters).size != n_clusters:
        raise ValueError(f"cluster codes must use every value from 0 to {n_clusters - 1}")
    rng = np.random.default_rng([seed, stream, replicate])
    drawn = rng.integers(0, n_clusters, size=n_clusters, dtype=np.int64)
    multiplicity = np.bincount(drawn, minlength=n_clusters)
    return multiplicity[clusters]


def seed_draws(n_resamples: int, seed: int, stream: int, n_seeds: int = N_SEEDS) -> IntArray:
    """Seed positions drawn with replacement, shape (n_resamples, n_seeds)."""
    rng = np.random.default_rng([seed, stream])
    return rng.integers(0, n_seeds, size=(n_resamples, n_seeds), dtype=np.int64)


@dataclass(frozen=True)
class RunReplicates:
    """Macro-F1 of one run on all test cells and on every cell resample.

    `class_point` and `class_replicates` hold per-class F1 over `classes`, when requested.
    """

    point: float
    replicates: FloatArray
    classes: tuple[str, ...]
    class_point: FloatArray | None = None
    class_replicates: FloatArray | None = None


def _class_f1_from_flat(flat: FloatArray, n_labels: int) -> tuple[FloatArray, FloatArray]:
    cm = flat.reshape(n_labels, n_labels)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    denominator = support + cm.sum(axis=0)
    f1 = np.zeros(n_labels, dtype=np.float64)
    np.divide(2 * tp, denominator, out=f1, where=denominator > 0)
    return f1, support


class _Scorer:
    """Macro-F1 (and per-class F1) of one run over fixed classes, for any cell weights."""

    def __init__(self, run: RunPredictions, classes: Sequence[str]) -> None:
        self.n_labels = len(run.labels)
        code = {label: i for i, label in enumerate(run.labels)}
        missing = [c for c in classes if c not in code]
        if missing:
            raise ValueError(f"classes {missing} are not labels of run {run.record.run_id}")
        self.codes = np.array([code[c] for c in classes], dtype=np.int64)
        self.flat_codes = run.y_true * self.n_labels + run.y_pred
        self.n_cells = len(run.y_true)

    def __call__(self, weights: IntArray | None) -> tuple[float, FloatArray]:
        flat = np.bincount(
            self.flat_codes, weights=weights, minlength=self.n_labels * self.n_labels
        ).astype(np.float64)
        f1, support = _class_f1_from_flat(flat, self.n_labels)
        kept = support[self.codes] > 0
        class_f1 = np.where(kept, f1[self.codes], np.nan)
        return float(np.nanmean(class_f1)), class_f1


def run_replicates(
    runs: Sequence[RunPredictions],
    classes: Sequence[str],
    *,
    n_resamples: int,
    seed: int,
    stream: int,
    per_class: Sequence[bool] | None = None,
    clusters: IntArray | None = None,
) -> list[RunReplicates]:
    """Macro-F1 over `classes` of each run on all cells and on every cell resample.

    All runs must hold the same test cells in the same order; replicate b uses
    `cell_weights(n, b, seed, stream)` for every run, or, when `clusters` gives one
    cluster code per cell, `cluster_weights(clusters, b, seed, stream)`. As in
    `eval/score.py`, a class of `classes` with no true cell in a resample is left out of
    that resample's average; its per-class F1 is NaN there.

    Raises:
        ValueError: if the runs differ in their cells, a class is not among a run's labels,
            or `clusters` does not have one code per cell.
    """
    if not runs:
        return []
    first = runs[0]
    for run in runs[1:]:
        if run.barcodes != first.barcodes:
            raise ValueError(f"{run.record.run_id} has other test cells than {first.record.run_id}")
    flags = list(per_class) if per_class is not None else [False] * len(runs)
    scorers = [_Scorer(run, classes) for run in runs]
    n = scorers[0].n_cells
    if clusters is not None and clusters.shape != (n,):
        raise ValueError(f"expected one cluster code per cell ({n}), found {clusters.shape}")
    points = [scorer(None) for scorer in scorers]
    reps = np.empty((len(runs), n_resamples), dtype=np.float64)
    class_reps = {
        i: np.empty((n_resamples, len(classes)), dtype=np.float64)
        for i, flag in enumerate(flags)
        if flag
    }
    for b in range(n_resamples):
        if clusters is None:
            weights = cell_weights(n, b, seed, stream)
        else:
            weights = cluster_weights(clusters, b, seed, stream)
        for i, scorer in enumerate(scorers):
            reps[i, b], class_f1 = scorer(weights)
            if i in class_reps:
                class_reps[i][b] = class_f1
    return [
        RunReplicates(
            point=points[i][0],
            replicates=reps[i],
            classes=tuple(classes),
            class_point=points[i][1] if i in class_reps else None,
            class_replicates=class_reps.get(i),
        )
        for i in range(len(runs))
    ]


def row_replicates(runs: Sequence[RunReplicates], draws: IntArray) -> tuple[float, FloatArray]:
    """(estimate, replicates) of the mean over seeds for one row.

    `runs` is the row's runs in seed order. A row with fewer runs than the draws have
    columns (B0 has one seed) maps every drawn position onto its runs modulo their number,
    which for one run means the seed draw has no effect.
    """
    if not runs:
        raise ValueError("a row needs at least one run")
    matrix = np.stack([r.replicates for r in runs])  # (seeds, B)
    positions = draws % len(runs)  # (B, n_seeds)
    columns = np.arange(matrix.shape[1])[:, None]
    reps = matrix[positions, columns].mean(axis=1)
    point = float(np.mean([r.point for r in runs]))
    return point, reps


def row_class_replicates(
    runs: Sequence[RunReplicates], draws: IntArray
) -> tuple[FloatArray, FloatArray]:
    """Per-class version of `row_replicates`: (estimate per class, replicates (B, classes))."""
    points, reps = [], []
    for r in runs:
        if r.class_point is None or r.class_replicates is None:
            raise ValueError("per-class replicates were not computed for this run")
        points.append(r.class_point)
        reps.append(r.class_replicates)
    cube = np.stack(reps)  # (seeds, B, classes)
    positions = draws % len(runs)
    columns = np.arange(cube.shape[1])[:, None]
    picked = cube[positions, columns, :]  # (B, n_seeds, classes)
    return np.nanmean(np.stack(points), axis=0), np.nanmean(picked, axis=1)


@dataclass(frozen=True)
class Estimate:
    """An estimate with its percentile interval and, for differences, a two-sided p."""

    estimate: float
    low: float
    high: float
    p: float | None = None


def interval(point: float, reps: FloatArray, confidence: float = 0.95) -> Estimate:
    """Percentile interval of the replicates around `point` (no p-value)."""
    tail = (1 - confidence) / 2
    finite = reps[np.isfinite(reps)]
    low, high = np.quantile(finite, [tail, 1 - tail])
    return Estimate(point, float(low), float(high))


def difference(point: float, reps: FloatArray, confidence: float = 0.95) -> Estimate:
    """A difference with its percentile interval and the p-value from inverting it.

    p = min(1, 2 min((1 + #{d* <= 0}) / (B + 1), (1 + #{d* >= 0}) / (B + 1))).
    """
    base = interval(point, reps, confidence)
    finite = reps[np.isfinite(reps)]
    n = finite.size
    below = (1 + int((finite <= 0).sum())) / (n + 1)
    above = (1 + int((finite >= 0).sum())) / (n + 1)
    return Estimate(base.estimate, base.low, base.high, min(1.0, 2 * min(below, above)))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()
