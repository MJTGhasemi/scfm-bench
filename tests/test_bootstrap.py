import math

import numpy as np
import pytest

from scfm_bench.eval.bootstrap import (
    Statistic,
    bootstrap_ci,
    paired_bootstrap,
    resample_indices,
)

N = 2000
Z95 = 1.959964
SETTINGS = {"n_resamples": 2000, "confidence": 0.95, "seed": 0}


def _mean_of(values: np.ndarray) -> Statistic:
    return lambda idx: float(values[idx].mean())


def test_ci_matches_the_known_interval_of_a_proportion() -> None:
    # Exactly 30% correct out of 2000: the interval of the mean is p +- z * sqrt(p(1-p)/n).
    correct = np.zeros(N)
    correct[:600] = 1.0
    half_width = Z95 * math.sqrt(0.3 * 0.7 / N)

    interval = bootstrap_ci(_mean_of(correct), N, **SETTINGS)

    assert interval.low == pytest.approx(0.3 - half_width, abs=0.003)
    assert interval.high == pytest.approx(0.3 + half_width, abs=0.003)


def test_ci_width_follows_the_confidence_level() -> None:
    correct = np.zeros(N)
    correct[:600] = 1.0
    wide = bootstrap_ci(_mean_of(correct), N, n_resamples=2000, confidence=0.95, seed=0)
    narrow = bootstrap_ci(_mean_of(correct), N, n_resamples=2000, confidence=0.5, seed=0)
    assert (wide.high - wide.low) / (narrow.high - narrow.low) == pytest.approx(
        Z95 / 0.674490, rel=0.1
    )


def test_ci_of_a_constant_is_a_point() -> None:
    interval = bootstrap_ci(_mean_of(np.ones(50)), 50, **SETTINGS)
    assert (interval.low, interval.high) == (1.0, 1.0)


def test_resamples_depend_only_on_n_and_seed() -> None:
    first = list(resample_indices(100, 3, seed=7))
    again = list(resample_indices(100, 3, seed=7))
    other = list(resample_indices(100, 3, seed=8))
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first[0], other[0])
    assert not np.array_equal(first[0], first[1])
    assert all(idx.shape == (100,) and idx.min() >= 0 and idx.max() < 100 for idx in first)


def test_paired_difference_of_identical_models_is_zero() -> None:
    correct = np.random.default_rng(0).random(N) < 0.6
    result = paired_bootstrap(_mean_of(correct), _mean_of(correct), N, **SETTINGS)
    assert (result.difference, result.low, result.high) == (0.0, 0.0, 0.0)
    assert not result.excludes_zero


def test_paired_difference_matches_the_known_interval() -> None:
    # B is A with 2% of the cells flipped from correct to wrong, so the per-cell difference
    # is 1 on 40 cells and 0 elsewhere: mean 0.02, standard error sqrt(0.02 * 0.98 / n).
    a = np.zeros(N)
    a[:1200] = 1.0
    b = a.copy()
    b[:40] = 0.0
    half_width = Z95 * math.sqrt(0.02 * 0.98 / N)

    result = paired_bootstrap(_mean_of(a), _mean_of(b), N, **SETTINGS)

    assert result.difference == pytest.approx(0.02)
    assert result.low == pytest.approx(0.02 - half_width, abs=0.001)
    assert result.high == pytest.approx(0.02 + half_width, abs=0.001)
    assert result.excludes_zero
    # Unpaired, the same 2-point difference would be inside the noise of either model.
    unpaired_half_width = Z95 * math.sqrt(2 * 0.6 * 0.4 / N)
    assert result.high - result.low < unpaired_half_width


def test_paired_difference_can_favour_b() -> None:
    a = np.zeros(N)
    b = np.ones(N)
    result = paired_bootstrap(_mean_of(a), _mean_of(b), N, **SETTINGS)
    assert result.difference == -1.0
    assert result.excludes_zero


@pytest.mark.parametrize(
    ("n", "n_resamples", "confidence"), [(0, 10, 0.95), (10, 0, 0.95), (10, 10, 1.0)]
)
def test_invalid_settings_are_rejected(n: int, n_resamples: int, confidence: float) -> None:
    with pytest.raises(ValueError, match=r"expected positive|confidence must be"):
        bootstrap_ci(lambda idx: 0.0, n, n_resamples=n_resamples, confidence=confidence, seed=0)
