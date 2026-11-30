"""Classification metrics, computed from a confusion matrix over integer label codes.

The scoring rule (docs/DECISIONS.md, Stage 2): macro-F1 is averaged over a given set of
classes, keeping only those with true cells in the scored set. A prediction of a class
outside that set is never averaged, but it still counts as a miss for the true class.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from scfm_bench.models.base import FloatArray

IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


def encode_labels(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> tuple[list[str], IntArray, IntArray]:
    """Map true and predicted labels to codes over their sorted union.

    Returns:
        (labels, true codes, predicted codes); `labels[code]` is the label.

    Raises:
        ValueError: if the two sequences differ in length or are empty.
    """
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError(
            f"expected two non-empty label sequences of equal length, "
            f"found {len(y_true)} and {len(y_pred)}"
        )
    labels = sorted(set(y_true) | set(y_pred))
    code = {label: i for i, label in enumerate(labels)}
    true = np.fromiter((code[v] for v in y_true), dtype=np.int64, count=len(y_true))
    pred = np.fromiter((code[v] for v in y_pred), dtype=np.int64, count=len(y_pred))
    return labels, true, pred


def confusion_matrix(true: IntArray, pred: IntArray, n_labels: int) -> IntArray:
    """Counts with true labels on rows and predicted labels on columns."""
    flat = np.bincount(true * n_labels + pred, minlength=n_labels * n_labels)
    return flat.reshape(n_labels, n_labels).astype(np.int64)


def support(cm: IntArray) -> IntArray:
    """True cells per class."""
    return np.asarray(cm.sum(axis=1), dtype=np.int64)


def class_f1(cm: IntArray) -> FloatArray:
    """F1 per class: 2TP / (2TP + FP + FN), and 0 where a class has no cell at all."""
    tp = np.diag(cm).astype(np.float64)
    denominator = (cm.sum(axis=0) + cm.sum(axis=1)).astype(np.float64)
    f1 = np.zeros_like(tp)
    np.divide(2 * tp, denominator, out=f1, where=denominator > 0)
    return f1


def class_recall(cm: IntArray) -> FloatArray:
    """Recall per class, and 0 where a class has no true cell."""
    tp = np.diag(cm).astype(np.float64)
    n_true = cm.sum(axis=1).astype(np.float64)
    recall = np.zeros_like(tp)
    np.divide(tp, n_true, out=recall, where=n_true > 0)
    return recall


def _supported(cm: IntArray, classes: IntArray) -> IntArray:
    kept = classes[support(cm)[classes] > 0]
    if kept.size == 0:
        raise ValueError("none of the classes to average over has a true cell in the scored set")
    return kept


def macro_f1(cm: IntArray, classes: IntArray) -> float:
    """Mean F1 over those of `classes` (label codes) that have true cells.

    Raises:
        ValueError: if none of `classes` has a true cell.
    """
    return float(class_f1(cm)[_supported(cm, classes)].mean())


def balanced_accuracy(cm: IntArray, classes: IntArray) -> float:
    """Mean recall over those of `classes` (label codes) that have true cells.

    Raises:
        ValueError: if none of `classes` has a true cell.
    """
    return float(class_recall(cm)[_supported(cm, classes)].mean())


def accuracy(cm: IntArray) -> float:
    """Share of cells whose predicted label is the true label."""
    return float(np.trace(cm) / cm.sum())


def expected_calibration_error(confidence: FloatArray, correct: BoolArray, n_bins: int) -> float:
    """Expected calibration error with `n_bins` equal-width confidence bins.

    The sum over bins of (share of cells in the bin) x |accuracy - mean confidence|.
    Bin i holds confidences in (i/n_bins, (i+1)/n_bins]; a confidence of 0 goes to bin 0.

    Raises:
        ValueError: on empty or mismatched inputs, or confidences outside [0, 1].
    """
    if confidence.shape != correct.shape or confidence.size == 0:
        raise ValueError(
            f"expected matching non-empty arrays, found {confidence.shape} and {correct.shape}"
        )
    if confidence.min() < 0 or confidence.max() > 1:
        raise ValueError("confidences must be within [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges, right=True) - 1, 0, n_bins - 1)
    sum_confidence = np.bincount(bins, weights=confidence, minlength=n_bins)
    sum_correct = np.bincount(bins, weights=correct.astype(np.float64), minlength=n_bins)
    return float(np.abs(sum_correct - sum_confidence).sum() / confidence.size)
