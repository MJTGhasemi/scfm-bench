"""Test-set views for the Stage 9 analysis (docs/PLAN_STAGE9.md, sections 3 and 4).

A view says which predictions are scored together and what one bootstrap draw resamples.
Its resample units are cells. A unit may carry several predictions:

  - a simple view holds one prediction per cell (a test group of one run);
  - the pooled donor view of D1-donor holds one prediction per inDrop cell, made by the
    fold that held the cell's donor out;
  - the stacked technology view of D1-donor holds four predictions per cell, one per
    fold, and a drawn cell brings all four with it (section 4, addition 1).

Macro-F1 of a view is computed from the confusion matrix summed over all its
predictions, averaged over the view's classes (those with at least `min_cells` true
cells among the units). A replicate weights each unit by its multiplicity in one draw of
`hierarchical.cell_weights`, or of `hierarchical.cluster_weights` when the view names a
cluster per unit (donors in D3, technologies in the technology-level sensitivity).

This module holds no file access: it works on arrays of labels. `eval/stage9.py` reads
the predictions (through `eval/score.py`) and builds the parts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

from scfm_bench.eval import hierarchical as hb

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

# Replicates are computed this many at a time: the weight matrix of one block is
# (block, units) float32.
BLOCK = 250


@dataclass(frozen=True)
class Part:
    """The predictions one run contributes to a view.

    `units[i]` is the position, among the view's units, of the cell of prediction i.
    """

    units: IntArray
    true: tuple[str, ...]
    pred: tuple[str, ...]


def merged(labels: Sequence[str], merge: Mapping[str, str] | None) -> tuple[str, ...]:
    """`labels` with every label that is a key of `merge` replaced by its value."""
    if not merge:
        return tuple(labels)
    return tuple(merge.get(label, label) for label in labels)


def unit_truth(parts: Sequence[Part], n_units: int) -> tuple[str, ...]:
    """The true label of every unit, from the parts' saved true labels.

    Raises:
        ValueError: if a unit has no prediction, or two predictions of one unit disagree
            on its true label.
    """
    truth: list[str | None] = [None] * n_units
    for part in parts:
        for unit, label in zip(part.units.tolist(), part.true, strict=True):
            known = truth[unit]
            if known is None:
                truth[unit] = label
            elif known != label:
                raise ValueError(
                    f"unit {unit} has true label {known!r} in one run and {label!r} in another"
                )
    missing = [i for i, label in enumerate(truth) if label is None]
    if missing:
        raise ValueError(
            f"{len(missing)} of {n_units} units have no prediction, for example {missing[:3]}"
        )
    return tuple(str(label) for label in truth)


def supported_classes(truth: Sequence[str], min_cells: int) -> tuple[str, ...]:
    """Classes with at least `min_cells` units, in name order."""
    names, counts = np.unique(np.asarray(truth, dtype=str), return_counts=True)
    return tuple(str(n) for n, c in zip(names, counts, strict=True) if c >= min_cells)


def _counts(parts: Sequence[Part], n_units: int) -> tuple[sparse.csr_matrix, tuple[str, ...]]:
    """(units x labels^2) counts of (true, predicted) pairs, and the label order."""
    labels = tuple(sorted({label for part in parts for label in (*part.true, *part.pred)}))
    code = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    rows = np.concatenate([part.units for part in parts])
    cols = np.concatenate(
        [
            np.fromiter(
                (code[t] * n + code[p] for t, p in zip(part.true, part.pred, strict=True)),
                dtype=np.int64,
                count=len(part.true),
            )
            for part in parts
        ]
    )
    data = np.ones(rows.size, dtype=np.float32)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n_units, n * n))
    return matrix, labels


def _macro_f1(flat: npt.NDArray[np.floating], n_labels: int, codes: IntArray) -> FloatArray:
    """Macro-F1 over `codes` of every row of flattened confusion matrices.

    As in `eval/score.py`, a class with no true cell in a row is left out of that row's
    average; a row in which no class has a true cell is NaN.
    """
    cm = flat.astype(np.float64).reshape(-1, n_labels, n_labels)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    support = cm.sum(axis=2)
    denominator = support + cm.sum(axis=1)
    f1 = np.zeros_like(tp)
    np.divide(2 * tp, denominator, out=f1, where=denominator > 0)
    kept = support[:, codes] > 0
    total = np.where(kept, f1[:, codes], 0.0).sum(axis=1)
    n_kept = kept.sum(axis=1)
    out = np.full(cm.shape[0], np.nan)
    np.divide(total, n_kept, out=out, where=n_kept > 0)
    return out


def weight_block(
    n_units: int,
    replicates: range,
    seed: int,
    stream: int,
    clusters: IntArray | None,
) -> npt.NDArray[np.float32]:
    """Unit multiplicities of the given replicates, shape (len(replicates), n_units)."""
    block = np.empty((len(replicates), n_units), dtype=np.float32)
    for row, b in enumerate(replicates):
        if clusters is None:
            block[row] = hb.cell_weights(n_units, b, seed, stream)
        else:
            block[row] = hb.cluster_weights(clusters, b, seed, stream)
    return block


def view_replicates(
    unit_runs: Sequence[Sequence[Part]],
    n_units: int,
    classes: Sequence[str],
    *,
    n_resamples: int,
    seed: int,
    stream: int,
    clusters: IntArray | None = None,
) -> list[hb.RunReplicates]:
    """Macro-F1 over `classes` of each unit run on all units and on every resample.

    A unit run is the parts that are scored together for one (model, budget, seed): one
    part for a simple view, one per fold for a pooled or stacked view. Replicate b uses
    the same unit weights for every unit run.

    Raises:
        ValueError: if a class is not among a unit run's labels, a part names a unit
            outside 0..n_units-1, or `clusters` does not have one code per unit.
    """
    if clusters is not None and clusters.shape != (n_units,):
        raise ValueError(f"expected one cluster code per unit ({n_units}), found {clusters.shape}")
    prepared = []
    for parts in unit_runs:
        for part in parts:
            if part.units.size and (part.units.min() < 0 or part.units.max() >= n_units):
                raise ValueError(f"a part names a unit outside 0..{n_units - 1}")
        matrix, labels = _counts(parts, n_units)
        missing = [c for c in classes if c not in labels]
        if missing:
            raise ValueError(f"classes {missing} are not among the labels of a unit run")
        codes = np.array([labels.index(c) for c in classes], dtype=np.int64)
        prepared.append((matrix, len(labels), codes))
    points = [
        float(_macro_f1(np.asarray(matrix.sum(axis=0)), n_labels, codes)[0])
        for matrix, n_labels, codes in prepared
    ]
    reps = np.empty((len(prepared), n_resamples), dtype=np.float64)
    for start in range(0, n_resamples, BLOCK):
        block = range(start, min(start + BLOCK, n_resamples))
        weights = weight_block(n_units, block, seed, stream, clusters)
        for i, (matrix, n_labels, codes) in enumerate(prepared):
            reps[i, block.start : block.stop] = _macro_f1(weights @ matrix, n_labels, codes)
    return [
        hb.RunReplicates(point=points[i], replicates=reps[i], classes=tuple(classes))
        for i in range(len(prepared))
    ]
