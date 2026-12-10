from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as sk

from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval.score import load_run
from tests.test_score import make_run, random_labels


def test_cell_weights_draw_n_cells_reproducibly_per_stream() -> None:
    a = hb.cell_weights(50, 3, seed=1, stream=1)
    assert a.sum() == 50
    assert a.shape == (50,)
    assert np.array_equal(a, hb.cell_weights(50, 3, seed=1, stream=1))
    assert not np.array_equal(a, hb.cell_weights(50, 3, seed=1, stream=2))
    assert not np.array_equal(a, hb.cell_weights(50, 4, seed=1, stream=1))


def test_point_estimate_is_macro_f1_over_supported_classes(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(0)
    run = load_run(make_run(tmp_path, y_true, y_pred))
    (rep,) = hb.run_replicates([run], ["a", "b", "c"], n_resamples=20, seed=0, stream=1)
    expected = sk.f1_score(y_true, y_pred, labels=["a", "b", "c"], average="macro")
    assert rep.point == pytest.approx(expected)
    assert rep.replicates.shape == (20,)
    assert np.isfinite(rep.replicates).all()


def test_replicates_match_scoring_the_resampled_cells(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(1, n=120)
    run = load_run(make_run(tmp_path, y_true, y_pred))
    (rep,) = hb.run_replicates(
        [run], ["a", "b", "c"], n_resamples=5, seed=3, stream=7, per_class=[True]
    )
    for b in range(5):
        w = hb.cell_weights(120, b, seed=3, stream=7)
        idx = np.repeat(np.arange(120), w)
        t = [y_true[i] for i in idx]
        p = [y_pred[i] for i in idx]
        present = [c for c in ["a", "b", "c"] if c in t]
        assert rep.replicates[b] == pytest.approx(
            sk.f1_score(t, p, labels=present, average="macro")
        )
    assert rep.class_replicates is not None
    assert rep.class_replicates.shape == (5, 3)


def test_runs_on_other_cells_are_refused(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(0, n=30)
    a = load_run(make_run(tmp_path / "a", y_true, y_pred))
    b = load_run(make_run(tmp_path / "b", y_true, y_pred, barcodes=[f"x{i}" for i in range(30)]))
    with pytest.raises(ValueError, match="other test cells"):
        hb.run_replicates([a, b], ["a"], n_resamples=2, seed=0, stream=1)


def _fixed(point: float, n: int) -> hb.RunReplicates:
    return hb.RunReplicates(point=point, replicates=np.full(n, point), classes=("a",))


def test_identical_seeds_gain_nothing_from_the_seed_draw() -> None:
    reps = np.linspace(0.5, 0.7, 100)
    run = hb.RunReplicates(point=0.6, replicates=reps, classes=("a",))
    draws = hb.seed_draws(100, seed=0, stream=3)
    point, row = hb.row_replicates([run] * 5, draws)
    assert point == pytest.approx(0.6)
    assert np.allclose(row, reps)


def test_seed_draw_averages_the_drawn_seeds() -> None:
    runs = [_fixed(v, 400) for v in (0.0, 0.0, 1.0, 1.0, 1.0)]
    draws = hb.seed_draws(400, seed=0, stream=3)
    point, row = hb.row_replicates(runs, draws)
    assert point == pytest.approx(0.6)
    expected = (draws >= 2).mean(axis=1)
    assert np.allclose(row, expected)
    assert row.std() > 0


def test_one_seed_row_ignores_the_seed_draw() -> None:
    draws = hb.seed_draws(10, seed=0, stream=3)
    _, row = hb.row_replicates([_fixed(0.3, 10)], draws)
    assert np.allclose(row, 0.3)


def test_difference_p_value_from_the_replicates() -> None:
    e = hb.difference(0.1, np.full(999, 0.1))
    assert e.p == pytest.approx(2 / 1000)
    centred = hb.difference(0.0, np.linspace(-1, 1, 1001))
    assert centred.p == pytest.approx(1.0)


def test_holm_matches_hand_computation() -> None:
    assert hb.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert hb.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


# ---- cluster (donor) bootstrap: docs/DECISIONS.md, 2026-12-10, post-hoc sensitivity ----


def test_cluster_weights_keep_each_clusters_cells_together() -> None:
    clusters = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3], dtype=np.int64)
    w = hb.cluster_weights(clusters, 5, seed=1, stream=9)
    per_cluster = [set(w[clusters == c].tolist()) for c in range(4)]
    assert all(len(values) == 1 for values in per_cluster)  # one multiplicity per cluster
    assert sum(values.pop() for values in per_cluster) == 4  # four clusters are drawn
    assert np.array_equal(w, hb.cluster_weights(clusters, 5, seed=1, stream=9))
    assert not np.array_equal(w, hb.cluster_weights(clusters, 6, seed=1, stream=9))


def test_cluster_weights_with_one_cell_per_cluster_are_the_cell_bootstrap() -> None:
    for b in range(5):
        cells = hb.cell_weights(40, b, seed=2, stream=4)
        clusters = hb.cluster_weights(np.arange(40, dtype=np.int64), b, seed=2, stream=4)
        assert np.array_equal(cells, clusters)


def test_cluster_weights_refuse_unused_or_negative_codes() -> None:
    with pytest.raises(ValueError, match="every value"):
        hb.cluster_weights(np.array([0, 2, 2], dtype=np.int64), 0, seed=0, stream=1)
    with pytest.raises(ValueError, match="non-negative"):
        hb.cluster_weights(np.array([-1, 0], dtype=np.int64), 0, seed=0, stream=1)


def _bootstrap_se(values: np.ndarray, clusters: np.ndarray | None, n: int = 2000) -> float:
    means = []
    for b in range(n):
        if clusters is None:
            w = hb.cell_weights(values.size, b, seed=7, stream=1)
        else:
            w = hb.cluster_weights(clusters, b, seed=7, stream=1)
        means.append(np.average(values, weights=w))
    return float(np.std(means))


def _clustered_values(donor_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """40 donors of 50 cells: value = donor effect + independent cell noise (sd 1)."""
    rng = np.random.default_rng(11)
    clusters = np.repeat(np.arange(40, dtype=np.int64), 50)
    values = rng.normal(0, donor_sd, size=40)[clusters] + rng.normal(0, 1, size=clusters.size)
    return values, clusters


def test_cluster_bootstrap_standard_error_matches_the_known_cluster_level_value() -> None:
    """With equal cluster sizes the bootstrap SE of the mean is sd(cluster means) / sqrt(C)."""
    values, clusters = _clustered_values(donor_sd=1.0)
    cluster_means = values.reshape(40, 50).mean(axis=1)
    known = cluster_means.std(ddof=0) / np.sqrt(40)
    assert _bootstrap_se(values, clusters) == pytest.approx(known, rel=0.05)


def test_cluster_bootstrap_is_wider_when_cells_within_a_donor_are_correlated() -> None:
    values, clusters = _clustered_values(donor_sd=1.0)
    by_cell, by_donor = _bootstrap_se(values, None), _bootstrap_se(values, clusters)
    # Intraclass correlation 0.5 with 50 cells per donor: design effect about 25, so the
    # donor-level standard error is about five times the cell-level one.
    assert by_donor > 3 * by_cell


def test_cluster_bootstrap_is_not_wider_when_cells_are_independent() -> None:
    values, clusters = _clustered_values(donor_sd=0.0)
    by_cell, by_donor = _bootstrap_se(values, None), _bootstrap_se(values, clusters)
    assert by_donor == pytest.approx(by_cell, rel=0.35)


def test_run_replicates_with_clusters_score_whole_donors(tmp_path: Path) -> None:
    """Macro-F1 replicates equal scoring the drawn donors' cells, and the interval widens
    when a model's errors are concentrated in some donors."""
    rng = np.random.default_rng(5)
    clusters = np.repeat(np.arange(12, dtype=np.int64), 30)
    y_true = rng.choice(["a", "b", "c"], size=clusters.size).tolist()
    wrong_donor = np.isin(clusters, [0, 1, 2, 3])  # every cell of four donors is wrong
    y_pred = ["d" if bad else t for t, bad in zip(y_true, wrong_donor, strict=True)]
    run = load_run(make_run(tmp_path, y_true, y_pred))
    classes = ["a", "b", "c"]
    (by_donor,) = hb.run_replicates(
        [run], classes, n_resamples=300, seed=3, stream=8, clusters=clusters
    )
    (by_cell,) = hb.run_replicates([run], classes, n_resamples=300, seed=3, stream=8)
    assert by_donor.point == by_cell.point
    for b in range(3):
        idx = np.repeat(np.arange(clusters.size), hb.cluster_weights(clusters, b, 3, 8))
        t, p = [y_true[i] for i in idx], [y_pred[i] for i in idx]
        expected = sk.f1_score(t, p, labels=classes, average="macro", zero_division=0)
        assert by_donor.replicates[b] == pytest.approx(expected)
    assert np.std(by_donor.replicates) > 3 * np.std(by_cell.replicates)
    with pytest.raises(ValueError, match="one cluster code per cell"):
        hb.run_replicates([run], classes, n_resamples=2, seed=0, stream=1, clusters=clusters[:5])
