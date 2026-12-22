"""Test-set views of the Stage 9 analysis: pooled and stacked predictions, cluster draws."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as sk

from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval import views as vw
from scfm_bench.eval.score import load_run
from tests.test_score import make_run, random_labels

CLASSES = ["a", "b", "c"]
SETTINGS = {"n_resamples": 6, "seed": 5, "stream": 11}


def _part(units: list[int], true: list[str], pred: list[str]) -> vw.Part:
    return vw.Part(np.array(units, dtype=np.int64), tuple(true), tuple(pred))


def _f1(true: list[str], pred: list[str], classes: list[str] = CLASSES) -> float:
    present = [c for c in classes if c in true]
    return float(sk.f1_score(true, pred, labels=present, average="macro"))


def test_a_simple_view_reproduces_the_stage_7_replicates(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(2, n=150)
    run = load_run(make_run(tmp_path, y_true, y_pred))
    (old,) = hb.run_replicates([run], CLASSES, n_resamples=40, seed=3, stream=7)
    part = _part(list(range(150)), y_true, y_pred)
    (new,) = vw.view_replicates([[part]], 150, CLASSES, n_resamples=40, seed=3, stream=7)
    assert new.point == pytest.approx(old.point, abs=1e-12)
    assert np.allclose(new.replicates, old.replicates, atol=1e-12)


def test_hand_computed_stacked_view() -> None:
    # Two cells, each predicted by two folds. Cell 0 is an `a` called a then b; cell 1 is a
    # `b` called b twice. Stacked: a has 1 of 2 found and no false call (F1 2/3); b has 2 of
    # 2 found and one false call (F1 4/5).
    parts = [_part([0, 1], ["a", "b"], ["a", "b"]), _part([0, 1], ["a", "b"], ["b", "b"])]
    (rep,) = vw.view_replicates([parts], 2, ["a", "b"], **SETTINGS)
    assert rep.point == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_a_drawn_cell_brings_all_its_predictions() -> None:
    rng = np.random.default_rng(0)
    n = 60
    truth = rng.choice(CLASSES, size=n, p=[0.5, 0.3, 0.2]).tolist()
    folds = [rng.choice(CLASSES, size=n).tolist() for _ in range(4)]
    # Each fold saves its cells in another order.
    orders = [rng.permutation(n).tolist() for _ in range(4)]
    parts = [
        _part(order, [truth[i] for i in order], [fold[i] for i in order])
        for order, fold in zip(orders, folds, strict=True)
    ]
    (rep,) = vw.view_replicates([parts], n, CLASSES, **SETTINGS)
    assert rep.point == pytest.approx(_f1(truth * 4, [p for fold in folds for p in fold]))
    for b in range(SETTINGS["n_resamples"]):
        drawn = np.repeat(np.arange(n), hb.cell_weights(n, b, SETTINGS["seed"], SETTINGS["stream"]))
        true = [truth[i] for i in drawn] * 4
        pred = [fold[i] for fold in folds for i in drawn]
        assert rep.replicates[b] == pytest.approx(_f1(true, pred))


def test_a_pooled_view_scores_each_cell_once_by_its_own_fold() -> None:
    rng = np.random.default_rng(1)
    sizes = [20, 35, 15]
    truth = rng.choice(CLASSES, size=sum(sizes)).tolist()
    pred = rng.choice(CLASSES, size=sum(sizes)).tolist()
    bounds = np.cumsum([0, *sizes])
    parts = [
        _part(list(range(lo, hi)), truth[lo:hi], pred[lo:hi])
        for lo, hi in itertools.pairwise(bounds.tolist())
    ]
    (rep,) = vw.view_replicates([parts], sum(sizes), CLASSES, **SETTINGS)
    assert rep.point == pytest.approx(_f1(truth, pred))
    drawn = np.repeat(np.arange(sum(sizes)), hb.cell_weights(sum(sizes), 0, 5, 11))
    assert rep.replicates[0] == pytest.approx(
        _f1([truth[i] for i in drawn], [pred[i] for i in drawn])
    )


def test_cluster_draws_keep_a_clusters_cells_together() -> None:
    rng = np.random.default_rng(2)
    n = 80
    clusters = np.repeat(np.arange(4, dtype=np.int64), 20)
    truth = rng.choice(CLASSES, size=n).tolist()
    pred = rng.choice(CLASSES, size=n).tolist()
    part = _part(list(range(n)), truth, pred)
    (rep,) = vw.view_replicates([[part]], n, CLASSES, clusters=clusters, **SETTINGS)
    for b in range(SETTINGS["n_resamples"]):
        weights = hb.cluster_weights(clusters, b, SETTINGS["seed"], SETTINGS["stream"])
        drawn = np.repeat(np.arange(n), weights)
        assert rep.replicates[b] == pytest.approx(
            _f1([truth[i] for i in drawn], [pred[i] for i in drawn])
        )
    with pytest.raises(ValueError, match="one cluster code per unit"):
        vw.view_replicates([[part]], n, CLASSES, clusters=clusters[:5], **SETTINGS)


def test_a_class_without_a_drawn_cell_is_left_out_of_that_replicate() -> None:
    # Cluster 1 holds the only cells of c. A draw without it averages over a and b alone.
    clusters = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    part = _part([0, 1, 2, 3, 4, 5], ["a", "a", "b", "b", "c", "c"], ["a", "b", "b", "b", "a", "a"])
    (rep,) = vw.view_replicates(
        [[part]], 6, CLASSES, n_resamples=40, seed=0, stream=1, clusters=clusters
    )
    without_c = (2 / 3 + 4 / 5) / 2  # a: 1 of 2 found; b: 2 found and one false call
    with_c_only = 0.0
    assert set(np.round(rep.replicates, 12)) >= {round(without_c, 12), with_c_only}
    assert rep.point == pytest.approx((2 * 1 / (2 + 3) + 4 / 5 + 0) / 3)


def test_all_unit_runs_share_the_draws() -> None:
    part = _part(list(range(30)), ["a"] * 15 + ["b"] * 15, ["a"] * 10 + ["b"] * 20)
    a, b = vw.view_replicates([[part], [part]], 30, ["a", "b"], **SETTINGS)
    assert np.array_equal(a.replicates, b.replicates)
    assert a.replicates.std() > 0


def test_unit_truth_refuses_disagreeing_or_missing_units() -> None:
    agree = [_part([0, 1], ["a", "b"], ["a", "a"]), _part([1, 0], ["b", "a"], ["a", "a"])]
    assert vw.unit_truth(agree, 2) == ("a", "b")
    with pytest.raises(ValueError, match="true label 'a' in one run and 'b' in another"):
        vw.unit_truth([_part([0], ["a"], ["a"]), _part([0], ["b"], ["a"])], 1)
    with pytest.raises(ValueError, match="1 of 3 units have no prediction"):
        vw.unit_truth(agree, 3)


def test_classes_need_enough_cells_and_labels_merge() -> None:
    truth = ["a"] * 20 + ["b"] * 19 + ["c"]
    assert vw.supported_classes(truth, 1) == ("a", "b", "c")
    assert vw.supported_classes(truth, 20) == ("a",)
    assert vw.merged(["a", "b", "c"], {"b": "x", "c": "x"}) == ("a", "x", "x")
    assert vw.merged(["a"], None) == ("a",)


def test_bad_inputs_are_refused() -> None:
    part = _part([0, 1], ["a", "b"], ["a", "a"])
    with pytest.raises(ValueError, match=r"classes \['z'\] are not among the labels"):
        vw.view_replicates([[part]], 2, ["a", "z"], **SETTINGS)
    with pytest.raises(ValueError, match=r"outside 0\.\.0"):
        vw.view_replicates([[part]], 1, ["a"], **SETTINGS)
