from pathlib import Path

import pandas as pd
import pytest

from scfm_bench.config import RunConfig
from scfm_bench.eval import score
from scfm_bench.report import overlap, sanity, tables

from .test_score import SHIFT_NAME, _grouped_run, make_run, random_labels, scoring_config


def _summary(tmp_path: Path) -> pd.DataFrame:
    ood_true, ood_pred = random_labels(seed=3)
    iid_true, iid_pred = random_labels(seed=4)
    make_run(tmp_path, ood_true, ood_pred, split="ood")
    make_run(tmp_path, [*iid_true, "e"], [*iid_pred, "a"], split="iid")
    return score.build_summary(scoring_config(tmp_path))


def _grid_summary(tmp_path: Path) -> pd.DataFrame:
    """Majority plus two models, two seeds, full data on both splits and one few-shot k."""
    ood_true, _ = random_labels(seed=1, n=300)
    iid_true, _ = random_labels(seed=2, n=300)
    make_run(tmp_path, ood_true, ["a"] * 300, split="ood", model="majority")
    make_run(tmp_path, iid_true, ["a"] * 300, split="iid", model="majority")
    for seed in (0, 1):
        for model, ood_errors, iid_errors in (("lr", 30 + 6 * seed, 6), ("scvi-lr", 60, 9)):
            ood_pred = ["d"] * ood_errors + ood_true[ood_errors:]
            iid_pred = ["d"] * iid_errors + iid_true[iid_errors:]
            few_pred = ["d"] * (ood_errors + 60) + ood_true[ood_errors + 60 :]
            unlabelled = 900 if model == "scvi-lr" else 0
            make_run(tmp_path, ood_true, ood_pred, split="ood", model=model, seed=seed)
            make_run(tmp_path, iid_true, iid_pred, split="iid", model=model, seed=seed)
            make_run(
                tmp_path, ood_true, few_pred, model=model, seed=seed, k=5, n_unlabelled=unlabelled
            )
    return score.build_summary(scoring_config(tmp_path))


def test_robustness_gap_uses_the_ood_classes_and_reports_their_count(tmp_path: Path) -> None:
    summary = _summary(tmp_path)

    [gap] = tables.robustness_gap(summary).to_dict("records")

    iid_matched = summary[(summary["split"] == "iid") & (summary["scope"] == "ood_classes")].iloc[0]
    iid_all = summary[(summary["split"] == "iid") & (summary["scope"] == "test")].iloc[0]
    ood = summary[summary["split"] == "ood"].iloc[0]
    assert gap["classes"] == 3
    assert iid_all["n_classes"] == 4
    assert gap["IID macro-F1"] == pytest.approx(iid_matched["macro_f1"], abs=1e-4)
    assert gap["IID macro-F1"] != pytest.approx(iid_all["macro_f1"], abs=1e-4)
    assert gap["OOD macro-F1"] == pytest.approx(ood["macro_f1"], abs=1e-4)
    assert gap["gap (IID - OOD)"] == pytest.approx(
        iid_matched["macro_f1"] - ood["macro_f1"], abs=1e-4
    )
    assert gap["gap 95% CI"] == (
        f"[{iid_matched['gap_ci_low']:.4f}, {iid_matched['gap_ci_high']:.4f}]"
    )


def test_robustness_gap_refuses_mismatched_classes(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    is_matched = summary["scope"] == "ood_classes"
    summary.loc[is_matched, "classes"] = pd.Series([["a", "b"]], index=summary.index[is_matched])
    with pytest.raises(ValueError, match="different classes"):
        tables.robustness_gap(summary)


def test_per_run_render_has_every_section_and_headline_row(tmp_path: Path) -> None:
    summary = _summary(tmp_path)

    text = tables.render(summary, per_run=True)
    scores = tables.scores_table(summary)

    assert "## Scores on the whole test set, per run" in text
    assert "## Robustness gap on matching classes, per run" in text
    assert "(no rows)" in text  # no group scores in this summary
    assert scores["split"].tolist() == ["iid", "ood"]
    assert scores["k"].tolist() == ["full", "full"]


def test_few_shot_k_is_shown_as_an_integer(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    summary["k"] = pd.array([None, None, 25], dtype="Int64")  # the OOD run
    assert sorted(tables.scores_table(summary)["k"]) == ["25", "full"]


def test_results_table_aggregates_over_seeds(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)

    table = tables.results_table(summary)

    lr = table[(table["model"] == "lr") & (table["split"] == "ood") & (table["k"] == "full")]
    [row] = lr.to_dict("records")
    runs = summary[
        (summary["model"] == "lr")
        & (summary["split"] == "ood")
        & summary["k"].isna()
        & (summary["scope"] == "test")
    ]
    assert len(runs) == 2
    assert row["seeds"] == 2
    assert row["macro-F1 mean"] == pytest.approx(runs["macro_f1"].mean(), abs=1e-4)
    assert row["std over seeds"] == pytest.approx(runs["macro_f1"].std(ddof=1), abs=1e-4)
    assert row["std over seeds"] > 0
    # The mean of per-seed interval bounds is not an interval of the mean: no longer shown.
    assert "mean per-seed 95% CI" not in row
    assert tables.SEED_MEAN_CI not in row
    assert row["fit s / run"] == 1.5

    # One seed: the spread is shown as missing, not as zero.
    majority = table[table["model"] == "majority"]
    assert majority["seeds"].tolist() == [1, 1]
    assert majority["std over seeds"].isna().all()
    assert "| - |" in tables.to_markdown(majority)
    # Few-shot rows come before full data within a dataset and split.
    assert table[table["split"] == "ood"]["k"].tolist()[0] == "5"


def test_semi_supervised_runs_are_marked_in_every_table(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)

    results = tables.results_table(summary)
    few = results[results["k"] == "5"]["model"].tolist()
    full = results[results["k"] == "full"]["model"].tolist()
    assert sorted(few) == ["lr", "scvi-lr (semi-supervised)"]
    assert "scvi-lr" in full
    assert "scvi-lr (semi-supervised)" not in full

    curve = tables.label_efficiency_table(summary)
    assert curve["model"].tolist() == [
        "lr",
        "majority",
        "scvi-lr (semi-supervised at k < full)",
    ]
    per_run = tables.scores_table(summary)
    marked = per_run[per_run["model"].str.contains("semi-supervised")]
    assert set(marked["k"]) == {"5"}
    assert len(marked) == 2
    text = tables.render(summary)
    assert text.count("scvi-lr (semi-supervised)") >= 1
    assert "scvi-lr (semi-supervised at k < full)" in text


def test_label_efficiency_has_one_column_per_budget_in_order(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)
    curve = tables.label_efficiency_table(summary)

    assert curve.columns.tolist() == ["dataset", "model", "k=5", "k=full"]
    lr = curve[curve["model"] == "lr"].iloc[0]
    runs = summary[(summary["model"] == "lr") & (summary["k"] == 5)]
    assert lr["k=5"] == (
        f"{runs['macro_f1'].mean():.4f} ± {runs['macro_f1'].std(ddof=1):.4f} (n=2)"
    )
    majority = curve[curve["model"] == "majority"].iloc[0]
    assert majority["k=5"] == "-"  # B0 runs on full data only
    assert majority["k=full"].endswith("(n=1)")
    assert "±" not in majority["k=full"]


def test_robustness_gap_results_average_the_per_seed_gaps(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)

    table = tables.robustness_gap_results(summary)

    assert table["model"].tolist() == ["lr", "majority", "scvi-lr"]
    [lr] = table[table["model"] == "lr"].to_dict("records")
    gaps = summary[(summary["model"] == "lr") & summary["gap"].notna()]
    assert lr["seeds"] == 2
    assert lr["gap mean"] == pytest.approx(gaps["gap"].mean(), abs=1e-4)
    assert lr["gap std over seeds"] == pytest.approx(gaps["gap"].std(ddof=1), abs=1e-4)
    assert lr["IID macro-F1 mean"] - lr["OOD macro-F1 mean"] == pytest.approx(
        lr["gap mean"], abs=2e-4
    )
    assert "mean per-seed gap 95% CI" not in lr


def test_default_render_has_the_aggregated_sections_and_the_sanity_checks(tmp_path: Path) -> None:
    text = tables.render(_grid_summary(tmp_path))
    for title in (
        "## Results on the whole test set, over seeds",
        "## Label efficiency: OOD macro-F1 by labelled cells per class",
        "## Robustness gap on matching classes (full training data)",
        "## Sanity check: every baseline beats the majority class",
        "## Sanity check: IID is not below OOD by more than noise",
    ):
        assert title in text


def test_sanity_checks_pass_on_models_that_beat_the_majority(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)

    beats = sanity.beats_majority(summary)
    gaps = sanity.iid_not_below_ood(summary)

    assert set(beats["model"]) == {"lr", "scvi-lr"}
    assert set(beats["k"]) == {"5", "full"}
    assert (beats["check"] == "pass").all()
    assert (beats["runs above B0"] == beats["runs"]).all()
    # The IID check does not apply to the majority baseline.
    assert gaps["model"].tolist() == ["lr", "scvi-lr"]
    assert (gaps["check"] == "pass").all()
    assert sanity.failures(summary) == []


def test_sanity_checks_fail_on_a_model_at_the_floor_or_with_iid_below_ood(tmp_path: Path) -> None:
    ood_true, _ = random_labels(seed=1, n=300)
    iid_true, _ = random_labels(seed=2, n=300)
    make_run(tmp_path, ood_true, ["a"] * 300, split="ood", model="majority")
    make_run(tmp_path, iid_true, ["a"] * 300, split="iid", model="majority")
    # "floor" predicts the majority class too; "inverted" is far worse IID than OOD.
    make_run(tmp_path, ood_true, ["a"] * 300, split="ood", model="floor")
    make_run(tmp_path, iid_true, ["a"] * 300, split="iid", model="floor")
    make_run(tmp_path, ood_true, ood_true, split="ood", model="inverted")
    make_run(tmp_path, iid_true, ["d"] * 150 + iid_true[150:], split="iid", model="inverted")
    summary = score.build_summary(scoring_config(tmp_path))

    beats = sanity.beats_majority(summary).set_index(["model", "split"])["check"]
    gaps = sanity.iid_not_below_ood(summary).set_index("model")

    assert beats[("floor", "ood")] == "FAIL"
    assert beats[("floor", "iid")] == "FAIL"
    assert beats[("inverted", "ood")] == "pass"
    assert gaps.loc["inverted", "check"] == "FAIL"
    assert gaps.loc["inverted", "pairs below noise"] == 1
    assert "majority" not in gaps.index
    found = sanity.failures(summary)
    assert len(found) == 3
    summary_path = tmp_path.parent / "summary-for-sanity.parquet"
    summary.to_parquet(summary_path)
    with pytest.raises(SystemExit):
        sanity.main(["--summary", str(summary_path)])


def test_sanity_check_fails_when_the_majority_baseline_was_not_run(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(seed=1)
    make_run(tmp_path, y_true, y_pred, model="lr")
    summary = score.build_summary(scoring_config(tmp_path))
    [row] = sanity.beats_majority(summary).to_dict("records")
    assert row["check"] == "FAIL"
    assert pd.isna(row["B0 macro-F1"])


def test_timings_of_parallel_runs_are_marked_contended(tmp_path: Path) -> None:
    y_true, y_pred = random_labels(seed=1)
    make_run(tmp_path, y_true, y_pred, model="alone")
    make_run(tmp_path, y_true, y_pred, model="crowded", seed=0, concurrent_jobs=1)
    make_run(tmp_path, y_true, y_pred, model="crowded", seed=1, concurrent_jobs=8)
    table = tables.results_table(score.build_summary(scoring_config(tmp_path)))
    assert dict(zip(table["model"], table["timing"], strict=True)) == {
        "alone": "sequential",
        "crowded": "contended",
    }


def test_a_models_few_shot_note_is_shown_only_on_its_dataset_and_only_at_few_shot(
    tmp_path: Path,
) -> None:
    y_true, y_pred = random_labels(seed=1)
    params = {"few_shot_note": {"dataset": "toy", "text": "rank rule chosen on D1 validation"}}
    for dataset in ("toy", "other"):
        make_run(tmp_path, y_true, y_pred, dataset=dataset, model="pca-knn", model_params=params)
        make_run(
            tmp_path, y_true, y_pred, dataset=dataset, model="pca-knn", k=5, model_params=params
        )
    summary = score.build_summary(scoring_config(tmp_path))

    noted = summary[summary["note"].notna()]
    assert noted[["dataset", "k"]].to_dict("records") == [{"dataset": "toy", "k": 5}]

    results = tables.results_table(summary)
    marked = "pca-knn (rank rule chosen on D1 validation)"
    labels = {(r["dataset"], r["k"]): r["model"] for r in results.to_dict("records")}
    assert labels == {
        ("toy", "5"): marked,
        ("toy", "full"): "pca-knn",
        ("other", "5"): "pca-knn",
        ("other", "full"): "pca-knn",
    }
    curve = tables.label_efficiency_table(summary).set_index("dataset")["model"].to_dict()
    assert curve == {
        "toy": "pca-knn (rank rule chosen on D1 validation at k < full)",
        "other": "pca-knn",
    }
    assert marked in tables.render(summary, per_run=True)


def test_geneformer_rows_carry_the_pretraining_overlap_mark_in_every_table(
    tmp_path: Path,
) -> None:
    y_true, y_pred = random_labels(seed=1)
    for dataset in ("d1-pancreas", "d2-immune", "d3-ms"):
        for model in ("geneformer-knn", "scgpt-knn"):
            make_run(tmp_path, y_true, y_pred, dataset=dataset, model=model)
            make_run(tmp_path, y_true, y_pred, dataset=dataset, model=model, k=5)
    summary = score.build_summary(scoring_config(tmp_path))

    expected = {
        ("d1-pancreas", "geneformer-knn"): f"geneformer-knn [{overlap.PRESENT}]",
        ("d2-immune", "geneformer-knn"): f"geneformer-knn [{overlap.NOT_FOUND}]",
        ("d3-ms", "geneformer-knn"): f"geneformer-knn [{overlap.PRESENT}]",
        ("d1-pancreas", "scgpt-knn"): "scgpt-knn",
        ("d2-immune", "scgpt-knn"): "scgpt-knn",
        ("d3-ms", "scgpt-knn"): "scgpt-knn",
    }
    for table in (
        tables.results_table(summary),
        tables.scores_table(summary),
        tables.label_efficiency_table(summary),
    ):
        labels = {
            (r["dataset"], r["model"].split(" [")[0]): r["model"] for _, r in table.iterrows()
        }
        assert labels == expected
    rendered = tables.render(summary)
    assert rendered.count(f"[{overlap.PRESENT}]") >= 4
    assert f"[{overlap.PRESENT}] [{overlap.PRESENT}]" not in rendered


def test_the_overlap_mark_is_applied_once_and_kept_after_other_marks() -> None:
    table = pd.DataFrame(
        {"dataset": ["d3-ms", "d3-ms"], "model": ["geneformer-probe (semi-supervised)", "b1"]}
    )
    once = overlap.flag(table)
    assert list(once["model"]) == [
        f"geneformer-probe (semi-supervised) [{overlap.PRESENT}]",
        "b1",
    ]
    assert overlap.flag(once).equals(once)
    assert overlap.flag(pd.DataFrame({"model": ["geneformer-knn"]}))["model"][0] == "geneformer-knn"


def test_results_table_takes_the_two_level_interval_of_the_seed_mean(tmp_path: Path) -> None:
    summary = _grid_summary(tmp_path)
    test_rows = summary[(summary["scope"] == "test") & (summary["split"] == "ood")]
    keys = test_rows.assign(k=["full" if pd.isna(v) else str(int(v)) for v in test_rows["k"]])[
        ["dataset", "split", "k", "model"]
    ].drop_duplicates()
    intervals = keys.assign(
        macro_f1_low=0.1, macro_f1_high=0.9, deterministic=keys["model"] == "lr"
    )

    table = tables.results_table(summary, intervals)

    ood = table[table["split"] == "ood"]
    assert set(ood[tables.SEED_MEAN_CI]) <= {"[0.1000, 0.9000]", "[0.1000, 0.9000] (cells only)"}
    lr = ood[ood["model"] == "lr"][tables.SEED_MEAN_CI].tolist()
    assert all(v.endswith("(cells only)") for v in lr)
    assert set(table[table["split"] == "iid"][tables.SEED_MEAN_CI]) == {"-"}


def test_sanity_check_compares_with_the_majority_within_each_test_group(
    frozen_shift: tuple[RunConfig, Path], tmp_path: Path
) -> None:
    _, directory = frozen_shift
    runs_dir = tmp_path / "runs"
    # "model-a" calls every cell of `far` a, exactly as the majority does: it must fail
    # there, and pass in `near`, where it finds the b cells the majority misses.
    _, groups = _grouped_run(runs_dir, directory)
    barcodes = [*groups["near"], *groups["far"]]
    truth = ["a"] * 4 + ["b"] * (len(groups["near"]) - 4)
    truth += ["c"] * 3 + ["a"] * (len(groups["far"]) - 3)
    majority = {"dataset": SHIFT_NAME, "barcodes": barcodes, "splits_dir": directory}
    make_run(runs_dir, truth, ["a"] * len(truth), model="majority", **majority)
    config = scoring_config(runs_dir, test_group_datasets=[SHIFT_NAME])
    summary = score.build_summary(config)

    table = sanity.beats_majority_by_test_group(summary).set_index("test group")

    assert table.index.tolist() == ["far", "near"]
    assert table["check"].to_dict() == {"far": "FAIL", "near": "pass"}
    assert table.loc["far", "B0 macro-F1"] == table.loc["far", "lowest macro-F1"]
    found = sanity.failures(summary)
    assert sum("within a test group" in line for line in found) == 1
    # Without the majority run every group fails; without grouped rows the table is empty.
    alone = summary[summary["model"] != "majority"]
    assert (sanity.beats_majority_by_test_group(alone)["check"] == "FAIL").all()
    assert sanity.beats_majority_by_test_group(_summary(tmp_path / "plain")).empty
