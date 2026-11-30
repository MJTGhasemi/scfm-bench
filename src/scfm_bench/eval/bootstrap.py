"""Percentile bootstrap over test cells: a confidence interval, and a paired difference.

Resamples depend only on the number of cells, the number of resamples and the seed, so
two models scored on the same test set are scored on the same resamples.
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


@dataclass(frozen=True)
class PairedDifference:
    """A minus B on the full test set, with a bootstrap interval on the difference."""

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


def resample_indices(n: int, n_resamples: int, seed: int) -> Iterator[IntArray]:
    """Yield `n_resamples` draws of `n` cell positions with replacement."""
    rng = np.random.default_rng(seed)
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
