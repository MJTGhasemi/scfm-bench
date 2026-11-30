import numpy as np
import pytest
from sklearn import metrics as sk

from scfm_bench.eval import metrics

CLASSES = ["alpha", "beta", "delta", "gamma", "rare"]


def _case(seed: int, n: int = 400) -> tuple[list[str], list[str]]:
    """Imbalanced labels; "rare" is sometimes never true and "gamma" is never predicted."""
    rng = np.random.default_rng(seed)
    y_true = rng.choice(CLASSES, size=n, p=[0.5, 0.3, 0.15, 0.05, 0.0]).tolist()
    y_pred = rng.choice(CLASSES, size=n, p=[0.4, 0.3, 0.2, 0.0, 0.1]).tolist()
    return y_true, y_pred


@pytest.mark.parametrize("seed", range(5))
def test_metrics_match_scikit_learn(seed: int) -> None:
    y_true, y_pred = _case(seed)
    labels, true, pred = metrics.encode_labels(y_true, y_pred)
    cm = metrics.confusion_matrix(true, pred, len(labels))
    with_support = sorted(set(y_true))
    codes = np.array([labels.index(c) for c in with_support])

    assert "rare" in labels
    assert "rare" not in with_support
    np.testing.assert_array_equal(cm, sk.confusion_matrix(y_true, y_pred, labels=labels))
    np.testing.assert_allclose(
        metrics.class_f1(cm),
        sk.f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
    )
    assert metrics.macro_f1(cm, codes) == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=with_support, average="macro", zero_division=0)
    )
    assert metrics.accuracy(cm) == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert metrics.balanced_accuracy(cm, codes) == pytest.approx(
        sk.balanced_accuracy_score(y_true, y_pred)
    )


def test_macro_f1_over_a_subset_of_classes_matches_scikit_learn() -> None:
    y_true, y_pred = _case(seed=11)
    labels, true, pred = metrics.encode_labels(y_true, y_pred)
    cm = metrics.confusion_matrix(true, pred, len(labels))
    subset = ["alpha", "delta"]
    codes = np.array([labels.index(c) for c in subset])
    assert metrics.macro_f1(cm, codes) == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=subset, average="macro", zero_division=0)
    )


def test_absent_predicted_class_is_an_error_but_is_not_averaged() -> None:
    # a: one hit, one miss sent to the absent class c -> F1 2/3. b: F1 1.
    labels, true, pred = metrics.encode_labels(["a", "a", "b"], ["a", "c", "b"])
    cm = metrics.confusion_matrix(true, pred, len(labels))
    every_label = np.arange(len(labels))
    assert labels == ["a", "b", "c"]
    np.testing.assert_allclose(metrics.class_f1(cm), [2 / 3, 1.0, 0.0])
    # Averaged over a and b only (5/6), not over a, b and c (5/9).
    assert metrics.macro_f1(cm, every_label) == pytest.approx(5 / 6)
    assert metrics.balanced_accuracy(cm, every_label) == pytest.approx(0.75)
    assert metrics.accuracy(cm) == pytest.approx(2 / 3)


def test_macro_f1_fails_when_no_class_has_support() -> None:
    labels, true, pred = metrics.encode_labels(["a", "a"], ["a", "c"])
    cm = metrics.confusion_matrix(true, pred, len(labels))
    with pytest.raises(ValueError, match="has a true cell"):
        metrics.macro_f1(cm, np.array([labels.index("c")]))


def test_encode_labels_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        metrics.encode_labels(["a"], ["a", "b"])


def test_expected_calibration_error_hand_case() -> None:
    confidence = np.array([0.9, 0.9, 0.6, 0.6])
    correct = np.array([True, False, True, True])
    # Bin of 0.9: accuracy 0.5, gap 0.4, half the cells. Bin of 0.6: accuracy 1, gap 0.4.
    assert metrics.expected_calibration_error(confidence, correct, n_bins=10) == pytest.approx(0.4)


def test_expected_calibration_error_is_zero_when_calibrated() -> None:
    confidence = np.array([0.75] * 4 + [1.0] * 2)
    correct = np.array([True, True, True, False, True, True])
    assert metrics.expected_calibration_error(confidence, correct, n_bins=15) == pytest.approx(0.0)


def test_expected_calibration_error_bin_edges() -> None:
    # 0.5 belongs to the bin (0, 0.5] and 0.0 to the first bin; neither falls off the end.
    confidence = np.array([0.0, 0.5, 1.0])
    correct = np.array([False, True, True])
    assert metrics.expected_calibration_error(confidence, correct, n_bins=2) == pytest.approx(
        abs(1 - 0.5) / 3
    )


def test_expected_calibration_error_rejects_bad_confidence() -> None:
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        metrics.expected_calibration_error(np.array([1.2]), np.array([True]), n_bins=10)
