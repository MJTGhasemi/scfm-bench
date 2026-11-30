"""Percentile bootstrap over test cells: an interval, and intervals on differences.

Resamples depend only on the number of cells, the number of resamples, the seed and the
stream, so two models scored on the same test set are scored on the same resamples.

Three kinds of difference:
  paired      A minus B on one test set, both on the same resampled cells.
  unpaired    a statistic on one test set minus a statistic on another (the robustness
              gap: IID minus OOD). The two sets are resampled independently.
  paired gap  the gap of model A minus the gap of model B. Each side is resampled
              independently of the other side, and both models are scored on the same
              resampled cells of each side.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from scfm_bench.eval.metrics import IntArray

# Maps resampled cell positions (with repeats) to the value of a metric on those cells.
Statistic = Callable[[IntArray], float]


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


# Independent resampling streams for the two sides of a robustness gap. Stream 0 is the
# one every per-run interval uses.
IID_STREAM = 1
OOD_STREAM = 2


@dataclass(frozen=True)
class Difference:
    """A difference on the full test set(s), with a bootstrap interval on it."""

    difference: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """The plan's condition for claiming that one model beats the other."""
        return self.low > 0 or self.high < 0


def _check(n: int, n_resamples: int, confidence: float) -> None:
    if n <= 0 or n_resamples <= 0:
        raise ValueError(f"expected positive n and n_resamples, found {n} and {n_resamples}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be within (0, 1), found {confidence}")


# The name used before unpaired differences existed.
PairedDifference = Difference


def resample_indices(n: int, n_resamples: int, seed: int, stream: int = 0) -> Iterator[IntArray]:
    """Yield `n_resamples` draws of `n` cell positions with replacement.

    Different `stream` values give statistically independent draws for the same seed.
    """
    rng = np.random.default_rng(seed if stream == 0 else [seed, stream])
    for _ in range(n_resamples):
        yield rng.integers(0, n, size=n, dtype=np.int64)


def _percentile_interval(values: list[float], confidence: float) -> Interval:
    tail = (1 - confidence) / 2
    low, high = np.quantile(np.asarray(values, dtype=np.float64), [tail, 1 - tail])
    return Interval(float(low), float(high))


def bootstrap_ci(
    statistic: Statistic, n: int, *, n_resamples: int, confidence: float, seed: int
) -> Interval:
    """Percentile interval of `statistic` over resamples of `n` cells.

    Raises:
        ValueError: on a non-positive `n` or `n_resamples`, or `confidence` outside (0, 1).
            An error raised by `statistic` on a resample is not caught.
    """
    _check(n, n_resamples, confidence)
    values = [statistic(idx) for idx in resample_indices(n, n_resamples, seed)]
    return _percentile_interval(values, confidence)


def paired_bootstrap(
    statistic_a: Statistic,
    statistic_b: Statistic,
    n: int,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> PairedDifference:
    """Interval on `statistic_a - statistic_b`, both evaluated on the same resampled cells.

    Both statistics must index the same `n` test cells in the same order.

    Raises:
        ValueError: as `bootstrap_ci`.
    """
    _check(n, n_resamples, confidence)
    everything = np.arange(n, dtype=np.int64)
    differences = [
        statistic_a(idx) - statistic_b(idx) for idx in resample_indices(n, n_resamples, seed)
    ]
    interval = _percentile_interval(differences, confidence)
    return PairedDifference(
        difference=statistic_a(everything) - statistic_b(everything),
        low=interval.low,
        high=interval.high,
    )


def unpaired_difference(
    statistic_a: Statistic,
    n_a: int,
    statistic_b: Statistic,
    n_b: int,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> Difference:
    """Interval on `statistic_a - statistic_b` over two test sets resampled independently.

    A indexes `n_a` cells and is resampled on the IID stream; B indexes `n_b` cells and is
    resampled on the OOD stream.

    Raises:
        ValueError: as `bootstrap_ci`.
    """
    _check(n_a, n_resamples, confidence)
    _check(n_b, n_resamples, confidence)
    draws = zip(
        resample_indices(n_a, n_resamples, seed, IID_STREAM),
        resample_indices(n_b, n_resamples, seed, OOD_STREAM),
        strict=True,
    )
    differences = [statistic_a(idx_a) - statistic_b(idx_b) for idx_a, idx_b in draws]
    interval = _percentile_interval(differences, confidence)
    all_a, all_b = np.arange(n_a, dtype=np.int64), np.arange(n_b, dtype=np.int64)
    return Difference(statistic_a(all_a) - statistic_b(all_b), interval.low, interval.high)


def paired_gap_difference(
    iid_a: Statistic,
    ood_a: Statistic,
    iid_b: Statistic,
    ood_b: Statistic,
    n_iid: int,
    n_ood: int,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> Difference:
    """Interval on (gap of A) - (gap of B), where a gap is IID minus OOD.

    The IID and OOD test sets are resampled independently, and both models are evaluated
    on the same resampled cells of each side.

    Raises:
        ValueError: as `bootstrap_ci`.
    """
    _check(n_iid, n_resamples, confidence)
    _check(n_ood, n_resamples, confidence)

    def gap_difference(idx_iid: IntArray, idx_ood: IntArray) -> float:
        return (iid_a(idx_iid) - ood_a(idx_ood)) - (iid_b(idx_iid) - ood_b(idx_ood))

    draws = zip(
        resample_indices(n_iid, n_resamples, seed, IID_STREAM),
        resample_indices(n_ood, n_resamples, seed, OOD_STREAM),
        strict=True,
    )
    interval = _percentile_interval([gap_difference(i, o) for i, o in draws], confidence)
    everything = gap_difference(np.arange(n_iid, dtype=np.int64), np.arange(n_ood, dtype=np.int64))
    return Difference(everything, interval.low, interval.high)
