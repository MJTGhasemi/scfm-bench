import numpy as np
import pytest
from scipy import sparse

from scfm_bench.data.counts import CountPolicyError, apply_count_policy

CV_MAX = 0.01


def _policy(rows: list[list[float]], groups: list[str], drop: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    return apply_count_policy(
        sparse.csr_matrix(np.array(rows, dtype=np.float64)), np.array(groups), drop or {}, CV_MAX
    )


def test_integer_group_is_kept_unchanged() -> None:
    counts, keep, stats = _policy([[0, 3, 1], [2, 0, 7]], ["a", "a"])
    assert keep.all()
    assert counts.dtype == np.int32
    assert counts.toarray().tolist() == [[0, 3, 1], [2, 0, 7]]
    assert stats[0].action == "kept_integer"
    assert stats[0].noninteger_share == 0.0
    assert stats[0].max_abs_deviation == 0.0


def test_fractional_group_is_rounded_and_reported() -> None:
    # Hand-computed: 4 non-zero entries, 3 of them fractional; deviations
    # 0.25, 0.0, 0.5, 0.4; 0.5 rounds to 0 (ties to even), so 1 of 4 becomes zero.
    counts, keep, stats = _policy([[1.25, 2.0, 0.0], [0.5, 0.0, 9.6]], ["umi", "umi"])
    assert keep.all()
    assert counts.toarray().tolist() == [[1, 2, 0], [0, 0, 10]]
    assert counts.nnz == 3
    record = stats[0]
    assert record.action == "rounded"
    assert record.n_nonzero == 4
    assert record.noninteger_share == pytest.approx(0.75)
    assert record.max_abs_deviation == pytest.approx(0.5)
    assert record.rounded_to_zero_share == pytest.approx(0.25)
    assert record.min_nonzero == pytest.approx(0.5)
    # Source total 13.35, rounded total 13.
    assert record.total_change_share == pytest.approx((13 - 13.35) / 13.35)


def test_constant_total_group_is_dropped_as_normalized() -> None:
    rows = [[0.25, 0.75, 0.0], [0.5, 0.1, 0.4], [3.0, 1.0, 0.0]]
    counts, keep, stats = _policy(rows, ["tpm", "tpm", "umi"])
    assert keep.tolist() == [False, False, True]
    assert counts.toarray().tolist() == [[3, 1, 0]]
    by_group = {record.group: record for record in stats}
    assert by_group["tpm"].action == "dropped_normalized"
    assert by_group["tpm"].total_cv < CV_MAX
    assert by_group["umi"].action == "kept_integer"


def test_integer_group_with_constant_totals_is_not_dropped() -> None:
    # Constant totals alone do not make integer data normalized.
    _, keep, stats = _policy([[2, 2, 0], [1, 0, 3]], ["a", "a"])
    assert keep.all()
    assert stats[0].action == "kept_integer"


def test_configured_group_is_dropped_with_its_reason() -> None:
    counts, keep, stats = _policy([[1, 2], [5, 5]], ["x", "rpkm"], {"rpkm": "RPKM units"})
    assert keep.tolist() == [True, False]
    assert counts.shape == (1, 2)
    dropped = next(record for record in stats if record.group == "rpkm")
    assert dropped.action == "dropped_configured"
    assert dropped.reason == "RPKM units"


def test_configured_group_absent_from_data_fails() -> None:
    with pytest.raises(CountPolicyError, match="not in the data"):
        _policy([[1, 2]], ["x"], {"missing": "reason"})


def test_negative_values_fail() -> None:
    with pytest.raises(CountPolicyError, match="non-negative"):
        _policy([[1.0, -2.0]], ["x"])


def test_group_length_mismatch_fails() -> None:
    with pytest.raises(CountPolicyError, match="one group per cell"):
        _policy([[1, 2], [3, 4]], ["x"])
