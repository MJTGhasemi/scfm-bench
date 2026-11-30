"""The count policy: what happens to source values that are not integer counts.

Applied per count group (a technology, sample or study batch):

- A group in normalized units (TPM, RPKM) is dropped. Groups known to be normalized are
  listed in the dataset config; a group whose values sum to a constant per cell is
  detected here and dropped as well.
- Fractional values that estimate counts (UMI collision correction, Alevin multi-mapping)
  are rounded to the nearest integer, ties to even.
- Every group gets a record of how far its values were from integers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import sparse

CountAction = Literal["kept_integer", "rounded", "dropped_normalized", "dropped_configured"]
_DROPPED: tuple[CountAction, ...] = ("dropped_normalized", "dropped_configured")


class CountPolicyError(ValueError):
    """Raised when source values cannot be counts at all (negative or not finite)."""


@dataclass(frozen=True)
class CountGroupStats:
    """How one count group's stored (non-zero) values relate to integers."""

    group: str
    n_cells: int
    n_nonzero: int
    # Share of non-zero entries that are not integers.
    noninteger_share: float
    # Largest distance of any entry from its nearest integer.
    max_abs_deviation: float
    # Share of non-zero entries below or at 0.5, which rounding turns into zero.
    rounded_to_zero_share: float
    min_nonzero: float
    # Relative change of the group's total count caused by rounding (negative = lost).
    total_change_share: float
    # Coefficient of variation of per-cell totals; near zero means normalized data.
    total_cv: float
    action: CountAction
    reason: str

    @property
    def dropped(self) -> bool:
        return self.action in _DROPPED


def _describe(
    matrix: sparse.csr_matrix, group: str, configured_reason: str | None, total_cv_max: float
) -> CountGroupStats:
    values = np.asarray(matrix.data, dtype=np.float64)
    values = values[values != 0]
    if values.size and (not np.isfinite(values).all() or values.min() < 0):
        raise CountPolicyError(
            f"count group {group!r}: expected finite non-negative values, "
            f"found minimum {values.min()}"
        )
    rounded = np.rint(values)
    deviation = np.abs(values - rounded)
    n_nonzero = int(values.size)
    noninteger_share = float((deviation > 0).mean()) if n_nonzero else 0.0
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    mean_total = float(totals.mean()) if totals.size else 0.0
    total_cv = float(totals.std() / mean_total) if mean_total > 0 else 0.0

    action: CountAction
    if configured_reason is not None:
        action, reason = "dropped_configured", configured_reason
    elif noninteger_share > 0 and total_cv < total_cv_max:
        action = "dropped_normalized"
        reason = (
            f"values sum to a constant per cell (coefficient of variation {total_cv:.2g}, "
            f"threshold {total_cv_max:g}), so the group is normalized, not counts"
        )
    elif noninteger_share > 0:
        action, reason = "rounded", "fractional count estimates rounded to the nearest integer"
    else:
        action, reason = "kept_integer", "all values are integers"

    return CountGroupStats(
        group=group,
        n_cells=int(matrix.shape[0]),
        n_nonzero=n_nonzero,
        noninteger_share=noninteger_share,
        max_abs_deviation=float(deviation.max()) if n_nonzero else 0.0,
        rounded_to_zero_share=float((rounded == 0).mean()) if n_nonzero else 0.0,
        min_nonzero=float(values.min()) if n_nonzero else 0.0,
        total_change_share=float((rounded.sum() - values.sum()) / values.sum())
        if n_nonzero
        else 0.0,
        total_cv=total_cv,
        action=action,
        reason=reason,
    )


def apply_count_policy(
    values: sparse.csr_matrix,
    groups: npt.NDArray[np.str_],
    drop_groups: dict[str, str],
    total_cv_max: float,
) -> tuple[sparse.csr_matrix, npt.NDArray[np.bool_], list[CountGroupStats]]:
    """Apply the count policy to a cells-by-genes matrix.

    Args:
        values: source values, one row per cell.
        groups: the count group of each cell.
        drop_groups: group -> reason, for groups known to be in normalized units.
        total_cv_max: a group with fractional values whose per-cell totals vary less
            than this (coefficient of variation) is treated as normalized and dropped.

    Returns:
        (integer counts for the kept cells, mask of kept cells over the input rows,
        one record per group in sorted order).

    Raises:
        CountPolicyError: on negative or non-finite values, a length mismatch, or a
            configured group that is absent from the data.
    """
    if values.shape[0] != groups.shape[0]:
        raise CountPolicyError(
            f"expected one group per cell, found {groups.shape[0]} groups "
            f"for {values.shape[0]} cells"
        )
    present = sorted(set(groups.tolist()))
    missing = sorted(set(drop_groups) - set(present))
    if missing:
        raise CountPolicyError(
            f"configured drop groups {missing} are not in the data; found groups {present}"
        )

    values = sparse.csr_matrix(values)
    keep = np.ones(values.shape[0], dtype=bool)
    stats: list[CountGroupStats] = []
    for group in present:
        rows = np.flatnonzero(groups == group)
        record = _describe(values[rows], group, drop_groups.get(group), total_cv_max)
        stats.append(record)
        if record.dropped:
            keep[rows] = False

    kept = sparse.csr_matrix(values[np.flatnonzero(keep)])
    counts = sparse.csr_matrix(
        (np.rint(kept.data).astype(np.int32), kept.indices, kept.indptr), shape=kept.shape
    )
    counts.eliminate_zeros()
    counts.sort_indices()
    return counts, keep, stats
