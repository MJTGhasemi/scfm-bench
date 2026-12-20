import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from sklearn import metrics as sk

from scfm_bench import runner
from scfm_bench.config import RunConfig
from scfm_bench.data.schema import BATCH_COL
from scfm_bench.eval import score
from scfm_bench.eval.spec import BootstrapConfig, GroupScoreSpec, ScoringConfig
from scfm_bench.eval.summary import SUMMARY_COLUMNS, read_summary
from scfm_bench.provenance import RunRecord, Timings, file_sha256
from scfm_bench.splits.files import TEST_GROUPS_FILE, read_test_groups
from scfm_bench.splits.spec import SplitsConfig

from .test_baselines import PARAMS

CONFIDENCE = 0.8


def scoring_config(
    runs_dir: Path,
    *,
    groups: Sequence[GroupScoreSpec] = (),
    require_clean: bool = True,
    test_group_datasets: Sequence[str] = (),
) -> ScoringConfig:
    return ScoringConfig(
        runs_dir=runs_dir,
        summary_path=runs_dir.parent / "summary.parquet",
        bootstrap=BootstrapConfig(n_resamples=200, confidence=0.95, seed=0),
        ece_bins=10,
        require_clean_runs=require_clean,
        group_scores=list(groups),
        test_group_datasets=list(test_group_datasets),
    )


def make_run(
    runs_dir: Path,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    dataset: str = "toy",
    split: str = "ood",
    model: str = "model-a",
    barcodes: Sequence[str] | None = None,
    dataset_path: Path | None = None,
    splits_dir: Path | None = None,
    git_dirty: bool | None = False,
    concurrent_jobs: int = 1,
    seed: int = 0,
    k: int | None = None,
    n_unlabelled: int = 0,
    model_params: dict[str, object] | None = None,
) -> Path:
    """Write a run directory holding the given predictions, as the runner would."""
    barcodes = [f"cell{i}" for i in range(len(y_true))] if barcodes is None else barcodes
    classes = sorted(set(y_true) | set(y_pred))
    proba = np.full((len(y_true), len(classes)), (1 - CONFIDENCE) / (len(classes) - 1))
    proba[np.arange(len(y_true)), [classes.index(c) for c in y_pred]] = CONFIDENCE
    suffix = ("" if k is None else f"__k{k}") + ("" if seed == 0 else f"__seed{seed}")
    run_dir = runs_dir / f"{dataset}__{split}__{model}{suffix}"
    run_dir.mkdir(parents=True)
    predictions = runner.build_predictions(barcodes, y_true, classes, proba)
    predictions.to_parquet(run_dir / runner.PREDICTIONS_FILE, index=False)
    record = RunRecord(
        run_id=run_dir.name,
        status=runner.STATUS_COMPLETE,
        started_at_utc="2026-01-01T00:00:00+00:00",
        dataset=dataset,
        split=split,
        model=model,
        regime="scratch",
        k=k,
        seed=seed,
        config={
            "dataset": {
                "name": dataset,
                "path": str(dataset_path),
                **({} if splits_dir is None else {"splits_dir": str(splits_dir)}),
            },
            "model": {"name": model, "params": model_params or {}},
        },
        config_sha256="c" * 64,
        data_sha256="d" * 64,
        split_sha256="e" * 64,
        predictions_sha256=file_sha256(run_dir / runner.PREDICTIONS_FILE),
        git_sha="f" * 40,
        git_dirty=git_dirty,
        n_train=1,
        n_val=1,
        n_test=len(y_true),
        classes=classes,
        packages={},
        hardware={},
        timings=Timings(load_data_s=0.0, fit_s=1.5, predict_s=0.5, total_s=2.0),
        n_unlabelled=n_unlabelled,
        concurrent_jobs=concurrent_jobs,
    )
    (run_dir / runner.RUN_RECORD_FILE).write_text(json.dumps(record.model_dump()))
    return run_dir


def random_labels(seed: int, n: int = 300) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    y_true = rng.choice(["a", "b", "c"], size=n, p=[0.6, 0.3, 0.1]).tolist()
    y_pred = rng.choice(["a", "b", "c", "d"], size=n, p=[0.5, 0.3, 0.1, 0.1]).tolist()
    return y_true, y_pred


def test_scores_a_runner_output_like_scikit_learn(smoke_config: RunConfig, tmp_path: Path) -> None:
    outcome = runner.run(smoke_config, seed=0, results_dir=tmp_path / "runs")
    predictions = pd.read_parquet(outcome.run_dir / runner.PREDICTIONS_FILE)

    [row] = score.score_run(outcome.run_dir, scoring_config(tmp_path / "runs"))

    y_true, y_pred = predictions["y_true"], predictions["y_pred"]
    assert set(row) == set(SUMMARY_COLUMNS)
    assert (row["scope"], row["group"], row["n_cells"]) == ("test", None, len(predictions))
    assert row["classes"] == sorted(set(y_true))
    assert row["macro_f1"] == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)
    )
    assert row["accuracy"] == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert row["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y_true, y_pred))
    assert row["macro_f1_ci_low"] <= row["macro_f1"] <= row["macro_f1_ci_high"]


def test_test_scope_averages_over_supported_classes_only(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(seed=1)
    run_dir = make_run(tmp_path, y_true, y_pred)

    [row] = score.score_run(run_dir, scoring_config(tmp_path))

    assert row["classes"] == ["a", "b", "c"]  # "d" is predicted but never true
    assert row["n_classes"] == 3
    assert row["macro_f1"] == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=["a", "b", "c"], average="macro", zero_division=0)
    )
    np.testing.assert_allclose(
        row["class_f1"],
        sk.f1_score(y_true, y_pred, labels=["a", "b", "c"], average=None, zero_division=0),
    )
    assert row["class_support"] == [y_true.count(c) for c in "abc"]
    assert row["macro_f1_ci_low"] < row["macro_f1"] < row["macro_f1_ci_high"]
    # Every prediction has confidence 0.8, so ECE is |accuracy - 0.8|.
    assert row["ece"] == pytest.approx(abs(row["accuracy"] - CONFIDENCE))
    assert (row["fit_s"], row["predict_s"], row["git_dirty"]) == (1.5, 0.5, False)


def test_iid_run_gets_a_row_over_the_ood_classes(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(seed=2)
    run_dir = make_run(tmp_path, y_true, y_pred, split="iid")

    rows = score.score_run(run_dir, scoring_config(tmp_path), ood_classes=("a", "c"))

    by_scope = {row["scope"]: row for row in rows}
    assert set(by_scope) == {"test", "ood_classes"}
    matched = by_scope["ood_classes"]
    assert matched["classes"] == ["a", "c"]
    assert matched["n_cells"] == len(y_true)  # no cell is dropped, only the average changes
    assert matched["macro_f1"] == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=["a", "c"], average="macro", zero_division=0)
    )
    assert matched["macro_f1"] != pytest.approx(by_scope["test"]["macro_f1"])
    assert matched["accuracy"] == by_scope["test"]["accuracy"]


def test_iid_run_missing_an_ood_class_is_an_error(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path, ["a", "b"], ["a", "a"], split="iid")
    with pytest.raises(score.ScoringError, match=r"no cell of \['z'\]"):
        score.score_run(run_dir, scoring_config(tmp_path), ood_classes=("a", "z"))


def test_ood_runs_must_agree_on_the_scored_classes(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path, ["a", "b"], ["a", "a"])
    with pytest.raises(score.ScoringError, match="another OOD run"):
        score.score_run(run_dir, scoring_config(tmp_path), ood_classes=("a", "b", "c"))


def test_group_scores_use_classes_with_enough_cells_in_the_group(
    adata: AnnData, tmp_path: Path
) -> None:
    dataset_path = tmp_path / "toy.h5ad"
    adata.write_h5ad(dataset_path)
    barcodes = adata.obs_names[:120].tolist()
    groups = adata.obs[BATCH_COL].astype(str).iloc[:120]
    assert groups.nunique() >= 2
    # Class "rare" has 3 cells per group: below the threshold of 5, so it is not averaged.
    y_true, y_pred = [], []
    for _, members in groups.groupby(groups):
        n = len(members)
        y_true += ["rare"] * 3 + ["a"] * ((n - 3) // 2) + ["b"] * (n - 3 - (n - 3) // 2)
        y_pred += ["a"] * 3 + ["a"] * ((n - 3) // 2) + ["rare"] * (n - 3 - (n - 3) // 2)
    order = np.concatenate([np.flatnonzero(groups == g) for g in sorted(set(groups))])
    run_dir = make_run(
        tmp_path / "runs",
        y_true,
        y_pred,
        barcodes=[barcodes[i] for i in order],
        dataset_path=dataset_path,
    )
    spec = GroupScoreSpec(dataset="toy", split="ood", column=BATCH_COL, min_test_cells_per_class=5)

    rows = score.score_run(run_dir, scoring_config(tmp_path / "runs", groups=[spec]))

    group_rows = [row for row in rows if row["scope"] == "group"]
    assert [row["group"] for row in group_rows] == sorted(set(groups))
    assert sum(row["n_cells"] for row in group_rows) == 120
    for row in group_rows:
        n_a = (row["n_cells"] - 3) // 2
        assert row["classes"] == ["a", "b"]
        # a: every a is found, plus 3 rare cells wrongly called a. b: never found.
        assert row["class_f1"] == pytest.approx([2 * n_a / (2 * n_a + 3), 0.0])
        assert row["macro_f1"] == pytest.approx(n_a / (2 * n_a + 3))
    [pooled] = [row for row in rows if row["scope"] == "test"]
    assert pooled["classes"] == ["a", "b", "rare"]


def test_group_scores_fail_without_the_dataset_file(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path, ["a", "b"], ["a", "a"], dataset_path=tmp_path / "missing.h5ad")
    spec = GroupScoreSpec(dataset="toy", split="ood", column=BATCH_COL, min_test_cells_per_class=1)
    with pytest.raises(score.ScoringError, match="not found"):
        score.score_run(run_dir, scoring_config(tmp_path, groups=[spec]))


def test_changed_predictions_are_refused(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path, ["a", "b"], ["a", "a"])
    path = run_dir / runner.PREDICTIONS_FILE
    table = pd.read_parquet(path)
    table.loc[1, "y_pred"] = "b"
    table.to_parquet(path, index=False)
    with pytest.raises(score.ScoringError, match="changed after the run"):
        score.score_run(run_dir, scoring_config(tmp_path))


def test_main_builds_the_summary_from_every_run(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ood_true, ood_pred = random_labels(seed=3)
    iid_true, iid_pred = random_labels(seed=4)
    make_run(runs_dir, ood_true, ood_pred, split="ood")
    make_run(runs_dir, [*iid_true, "e"], [*iid_pred, "a"], split="iid")
    (runs_dir / "half-written").mkdir()
    config_path = tmp_path / "scoring.yaml"
    config_path.write_text(
        f"runs_dir: {runs_dir}\nsummary_path: {tmp_path / 'out' / 'summary.parquet'}\n"
        "bootstrap: {n_resamples: 50, confidence: 0.95, seed: 0}\n"
        "ece_bins: 10\nrequire_clean_runs: true\n"
    )

    score.main(["--config", str(config_path)])

    summary = read_summary(tmp_path / "out" / "summary.parquet")
    assert summary[["split", "scope"]].apply(tuple, axis=1).tolist() == [
        ("iid", "ood_classes"),
        ("iid", "test"),
        ("ood", "test"),
    ]
    matched = summary.iloc[0]
    assert list(matched["classes"]) == ["a", "b", "c"]
    assert summary.iloc[1]["n_classes"] == 4  # the IID test set also has class e
    assert summary["k"].isna().all()
    assert not list((tmp_path / "out").glob(".tmp-*"))


def test_runs_from_a_dirty_tree_are_refused(tmp_path: Path) -> None:
    make_run(tmp_path, ["a", "b"], ["a", "a"], git_dirty=True)
    with pytest.raises(score.ScoringError, match="clean git tree"):
        score.build_summary(scoring_config(tmp_path))
    assert len(score.build_summary(scoring_config(tmp_path, require_clean=False))) == 1


def test_compare_runs_pairs_the_two_models(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    y_true = rng.choice(["a", "b", "c"], size=400).tolist()
    good = list(y_true)
    bad = [p if rng.random() > 0.3 else "a" for p in y_true]
    run_good = make_run(tmp_path, y_true, good, model="good")
    run_bad = make_run(tmp_path, y_true, bad, model="bad")
    config = scoring_config(tmp_path)

    result = score.compare_runs(run_good, run_bad, config)

    expected = 1.0 - sk.f1_score(y_true, bad, average="macro")
    assert result.difference == pytest.approx(expected)
    assert 0 < result.low < result.difference < result.high
    assert result.excludes_zero
    same = score.compare_runs(run_good, run_good, config)
    assert (same.difference, same.low, same.high) == (0.0, 0.0, 0.0)


def test_compare_runs_needs_the_same_test_cells(tmp_path: Path) -> None:
    run_a = make_run(tmp_path, ["a", "b"], ["a", "a"], model="one")
    run_b = make_run(tmp_path, ["a", "b"], ["a", "a"], model="two", barcodes=["x", "y"])
    with pytest.raises(score.ScoringError, match="same test cells"):
        score.compare_runs(run_a, run_b, scoring_config(tmp_path))


def test_gap_is_stored_on_the_iid_row_with_an_interval_from_independent_resamples(
    tmp_path: Path,
) -> None:
    ood_true, ood_pred = random_labels(seed=3, n=400)
    iid_true, _ = random_labels(seed=4, n=250)
    iid_pred = list(iid_true)
    iid_pred[:25] = ["d"] * 25  # a strong IID model with a few misses
    ood_dir = make_run(tmp_path, ood_true, ood_pred, split="ood")
    iid_dir = make_run(tmp_path, [*iid_true, "e"], [*iid_pred, "a"], split="iid")
    make_run(tmp_path, ood_true, ood_pred, split="ood", k=5)  # few-shot: never paired
    make_run(tmp_path, ood_true, ood_true, split="ood", seed=1)  # another seed: not its pair
    config = scoring_config(tmp_path)

    summary = score.build_summary(config)

    with_gap = summary[summary["gap"].notna()]
    [row] = with_gap.to_dict("records")
    assert (row["split"], row["scope"], row["seed"]) == ("iid", "ood_classes", 0)
    assert row["gap_ood_run_id"] == ood_dir.name
    ood_row = summary[(summary["run_id"] == ood_dir.name) & (summary["scope"] == "test")].iloc[0]
    assert row["gap"] == pytest.approx(row["macro_f1"] - ood_row["macro_f1"])
    assert row["gap_ci_low"] < row["gap"] < row["gap_ci_high"]
    assert row["gap_ci_low"] > 0

    # The interval is the unpaired one: wider than either side's own interval.
    iid_run, ood_run = score.load_run(iid_dir), score.load_run(ood_dir)
    direct = score.gap_interval(iid_run, ood_run, ("a", "b", "c"), config)
    assert (direct.difference, direct.low, direct.high) == pytest.approx(
        (row["gap"], row["gap_ci_low"], row["gap_ci_high"])
    )
    side_widths = [r["macro_f1_ci_high"] - r["macro_f1_ci_low"] for r in (row, ood_row)]
    assert row["gap_ci_high"] - row["gap_ci_low"] > max(side_widths)


def test_summary_records_training_cells_and_unlabelled_cells(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(seed=5)
    make_run(tmp_path, y_true, y_pred, k=5, n_unlabelled=900)
    [row] = score.build_summary(scoring_config(tmp_path)).to_dict("records")
    assert (row["n_train"], row["n_unlabelled"], row["k"]) == (1, 900, 5)
    assert row["total_s"] == 2.0
    assert pd.isna(row["gap"])


def test_compare_gaps_pairs_the_models_on_each_side(tmp_path: Path) -> None:
    ood_true, ood_a = random_labels(seed=6, n=400)
    iid_true, iid_a = random_labels(seed=7, n=300)
    ood_b = list(ood_a)
    for i in [i for i, (t, p) in enumerate(zip(ood_true, ood_a, strict=True)) if t != p][:60]:
        ood_b[i] = ood_true[i]  # B fixes 60 of A's OOD errors, so B's gap is smaller
    dirs = {
        "iid_a": make_run(tmp_path, iid_true, iid_a, split="iid", model="a"),
        "ood_a": make_run(tmp_path, ood_true, ood_a, split="ood", model="a"),
        "iid_b": make_run(tmp_path, iid_true, iid_a, split="iid", model="b"),
        "ood_b": make_run(tmp_path, ood_true, ood_b, split="ood", model="b"),
    }
    config = scoring_config(tmp_path)

    same = score.compare_gaps(dirs["iid_a"], dirs["ood_a"], dirs["iid_a"], dirs["ood_a"], config)
    assert (same.difference, same.low, same.high) == (0, 0, 0)

    found = score.compare_gaps(dirs["iid_a"], dirs["ood_a"], dirs["iid_b"], dirs["ood_b"], config)
    summary = score.build_summary(config)
    gaps = summary[summary["gap"].notna()].set_index("model")["gap"]
    assert found.difference == pytest.approx(gaps["a"] - gaps["b"])
    assert found.difference > 0
    assert found.excludes_zero

    other_cells = make_run(tmp_path, ood_true[:-1], ood_b[:-1], split="ood", model="c")
    with pytest.raises(score.ScoringError, match="did not predict the same test cells"):
        score.compare_gaps(dirs["iid_a"], dirs["ood_a"], dirs["iid_b"], other_cells, config)


SHIFT_NAME = "fixture-shift"


def _grouped_run(
    runs_dir: Path, directory: Path, **kwargs: object
) -> tuple[Path, dict[str, list[str]]]:
    """A run on the two-group fixture split with labels chosen by hand.

    `near`: 4 cells of a (2 called b), the rest b (all correct); no cell of c.
    `far`: 3 cells of c (all called a), the rest a (all correct); no cell of b.
    The cells are saved in an order that mixes the two groups.
    """
    groups = {name: list(cells) for name, cells in read_test_groups(directory).items()}
    near, far = groups["near"], groups["far"]
    truth = dict.fromkeys(near[:4], "a") | dict.fromkeys(near[4:], "b")
    called = dict.fromkeys(near[:2], "b") | dict.fromkeys(near[2:4], "a")
    called |= dict.fromkeys(near[4:], "b")
    truth |= dict.fromkeys(far[:3], "c") | dict.fromkeys(far[3:], "a")
    called |= dict.fromkeys(far, "a")
    order = sorted(truth, key=lambda barcode: barcode[::-1])
    run_dir = make_run(
        runs_dir,
        [truth[b] for b in order],
        [called[b] for b in order],
        dataset=SHIFT_NAME,
        barcodes=order,
        splits_dir=directory,
        **kwargs,  # type: ignore[arg-type]
    )
    return run_dir, groups


def test_each_test_group_is_its_own_scope_with_hand_computed_scores(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    run_dir, groups = _grouped_run(tmp_path / "runs", directory)
    n_near, n_far = len(groups["near"]), len(groups["far"])
    config = scoring_config(tmp_path / "runs", test_group_datasets=[SHIFT_NAME])

    rows = score.score_run(run_dir, config)

    by_group = {row["group"]: row for row in rows if row["scope"] == "test_group"}
    assert sorted(by_group) == ["far", "near"]
    assert [row["scope"] for row in rows] == ["test", "test_group", "test_group"]
    near, far = by_group["near"], by_group["far"]
    assert (near["n_cells"], far["n_cells"]) == (n_near, n_far)
    # near: a has 2 of 4 found and no false call; b has all n-4 found plus 2 false calls.
    n_b = n_near - 4
    assert near["classes"] == ["a", "b"]
    assert near["class_support"] == [4, n_b]
    assert near["class_f1"] == pytest.approx([2 * 2 / (2 * 2 + 2), 2 * n_b / (2 * n_b + 2)])
    assert near["macro_f1"] == pytest.approx((2 / 3 + n_b / (n_b + 1)) / 2)
    assert near["accuracy"] == pytest.approx((n_near - 2) / n_near)
    # far: a has all n-3 found plus 3 false calls; c is never found. b has no cell there
    # and is not averaged.
    n_a = n_far - 3
    assert far["classes"] == ["a", "c"]
    assert far["class_f1"] == pytest.approx([2 * n_a / (2 * n_a + 3), 0.0])
    assert far["macro_f1"] == pytest.approx(n_a / (2 * n_a + 3))
    for row in (near, far):
        assert row["macro_f1_ci_low"] <= row["macro_f1"] <= row["macro_f1_ci_high"]
    # The pooled row is still there and averages over all three classes.
    [pooled] = [row for row in rows if row["scope"] == "test"]
    assert pooled["classes"] == ["a", "b", "c"]
    assert pooled["n_cells"] == n_near + n_far


def test_test_group_scores_match_scikit_learn_on_a_real_run(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    run_config, directory = frozen_shift
    knn = {"name": "pca-knn", "kind": "pca_knn", "params": PARAMS["pca_knn"]}
    config = RunConfig.model_validate({**run_config.model_dump(), "model": knn})
    outcome = runner.run(config, seed=0, results_dir=tmp_path / "runs")
    predictions = pd.read_parquet(outcome.run_dir / runner.PREDICTIONS_FILE).set_index("barcode")

    rows = score.score_run(
        outcome.run_dir, scoring_config(tmp_path / "runs", test_group_datasets=[SHIFT_NAME])
    )

    groups = read_test_groups(directory)
    scored = {row["group"]: row for row in rows if row["scope"] == "test_group"}
    assert set(scored) == set(groups) == {"near", "far"}
    for name, barcodes in groups.items():
        cells = predictions.loc[list(barcodes)]
        labels = sorted(set(cells["y_true"]))
        assert scored[name]["n_cells"] == len(barcodes)
        assert scored[name]["classes"] == labels
        assert scored[name]["macro_f1"] == pytest.approx(
            sk.f1_score(
                cells["y_true"], cells["y_pred"], labels=labels, average="macro", zero_division=0
            )
        )
        assert scored[name]["accuracy"] == pytest.approx(
            sk.accuracy_score(cells["y_true"], cells["y_pred"])
        )


def test_a_dataset_that_is_not_listed_gets_no_test_group_rows(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    run_dir, _ = _grouped_run(tmp_path / "runs", directory)
    rows = score.score_run(run_dir, scoring_config(tmp_path / "runs"))
    assert [row["scope"] for row in rows] == ["test"]


def test_test_groups_must_hold_exactly_the_predicted_cells(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    config = scoring_config(tmp_path / "runs", test_group_datasets=[SHIFT_NAME, "toy"])
    # A run that predicted one cell fewer than the split's test side.
    barcodes = [b for cells in read_test_groups(directory).values() for b in cells][1:]
    short = make_run(
        tmp_path / "runs",
        ["a"] * len(barcodes),
        ["a"] * (len(barcodes) - 1) + ["b"],
        dataset=SHIFT_NAME,
        barcodes=barcodes,
        splits_dir=directory,
    )
    with pytest.raises(score.ScoringError, match="1 grouped cells were not predicted"):
        score.score_run(short, config)
    # A listed dataset whose run names no split directory, or one without test groups.
    no_dir = make_run(tmp_path / "runs", ["a", "b"], ["a", "a"])
    with pytest.raises(score.ScoringError, match="names no split directory"):
        score.score_run(no_dir, config)


def test_a_listed_dataset_without_test_groups_is_refused(
    frozen: tuple[RunConfig, SplitsConfig, Path], tmp_path: Path
) -> None:
    _, _, directory = frozen
    run_dir = make_run(tmp_path / "runs", ["a", "b"], ["a", "a"], splits_dir=directory)
    config = scoring_config(tmp_path / "runs", test_group_datasets=["toy"])
    with pytest.raises(score.ScoringError, match="has no named test groups"):
        score.score_run(run_dir, config)


def test_changed_test_group_file_is_refused(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    run_dir, _ = _grouped_run(tmp_path / "runs", directory)
    path = directory / TEST_GROUPS_FILE
    lines = path.read_text().splitlines()
    barcode, group = lines[1].split(",")
    lines[1] = f"{barcode},{'far' if group == 'near' else 'near'}"
    path.write_text("\n".join(lines) + "\n")
    config = scoring_config(tmp_path / "runs", test_group_datasets=[SHIFT_NAME])
    with pytest.raises(score.ScoringError, match="changed after it was frozen"):
        score.score_run(run_dir, config)


def test_summary_holds_the_test_group_rows(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    _grouped_run(tmp_path / "runs", directory)
    summary = score.build_summary(
        scoring_config(tmp_path / "runs", test_group_datasets=[SHIFT_NAME])
    )
    assert summary[["scope", "group"]].apply(tuple, axis=1).tolist() == [
        ("test", None),
        ("test_group", "far"),
        ("test_group", "near"),
    ]
