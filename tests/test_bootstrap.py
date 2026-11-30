import math

import numpy as np
import pytest

from scfm_bench.eval import bootstrap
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


def test_streams_are_independent_and_stream_zero_is_the_per_run_stream() -> None:
    default = list(bootstrap.resample_indices(50, 3, seed=7))
    zero = list(bootstrap.resample_indices(50, 3, seed=7, stream=0))
    iid = list(bootstrap.resample_indices(50, 3, seed=7, stream=bootstrap.IID_STREAM))
    ood = list(bootstrap.resample_indices(50, 3, seed=7, stream=bootstrap.OOD_STREAM))
    for a, b in zip(default, zero, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(default[0], iid[0])
    assert not np.array_equal(iid[0], ood[0])


def test_unpaired_difference_matches_the_known_answer_for_two_proportions() -> None:
    rng = np.random.default_rng(0)
    a = (rng.random(4000) < 0.8).astype(float)
    b = (rng.random(2500) < 0.6).astype(float)

    found = bootstrap.unpaired_difference(
        _mean_of(a), len(a), _mean_of(b), len(b), n_resamples=2000, confidence=0.95, seed=1
    )

    # Normal approximation for a difference of two independent proportions.
    standard_error = np.sqrt(a.var() / len(a) + b.var() / len(b))
    assert found.difference == pytest.approx(a.mean() - b.mean())
    assert found.low == pytest.approx(found.difference - 1.96 * standard_error, abs=0.003)
    assert found.high == pytest.approx(found.difference + 1.96 * standard_error, abs=0.003)
    assert found.excludes_zero


def test_unpaired_difference_of_equal_sized_sets_is_not_a_paired_difference() -> None:
    # With equal sizes a shared stream would resample both sides with the same positions
    # and the difference of a statistic with itself would have zero width.
    rng = np.random.default_rng(2)
    values = rng.random(500)
    found = bootstrap.unpaired_difference(
        _mean_of(values), 500, _mean_of(values), 500, n_resamples=500, confidence=0.95, seed=0
    )
    assert found.difference == 0
    assert found.high - found.low > 0.05
    assert not found.excludes_zero


def test_paired_gap_difference_scores_both_models_on_the_same_cells_of_each_side() -> None:
    rng = np.random.default_rng(3)
    iid_a = (rng.random(3000) < 0.9).astype(float)
    ood_a = (rng.random(2000) < 0.7).astype(float)
    # Model B agrees with A except on a few cells: it is 0.01 worse IID and 0.03 worse OOD.
    iid_b, ood_b = iid_a.copy(), ood_a.copy()
    iid_b[np.flatnonzero(iid_a)[:30]] = 0
    ood_b[np.flatnonzero(ood_a)[:60]] = 0
    args = {"n_resamples": 1000, "confidence": 0.95, "seed": 0}

    same = bootstrap.paired_gap_difference(
        _mean_of(iid_a), _mean_of(ood_a), _mean_of(iid_a), _mean_of(ood_a), 3000, 2000, **args
    )
    assert (same.difference, same.low, same.high) == (0, 0, 0)

    found = bootstrap.paired_gap_difference(
        _mean_of(iid_a), _mean_of(ood_a), _mean_of(iid_b), _mean_of(ood_b), 3000, 2000, **args
    )
    # (0.9 - 0.7) - (0.89 - 0.67) = -0.02 on these cells, exactly.
    assert found.difference == pytest.approx(-0.02)
    assert found.excludes_zero

    # Treating the two models' gaps as independent would not detect it.
    gap_a = bootstrap.unpaired_difference(_mean_of(iid_a), 3000, _mean_of(ood_a), 2000, **args)
    assert found.high - found.low < 0.5 * (gap_a.high - gap_a.low)
