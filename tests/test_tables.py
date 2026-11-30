from pathlib import Path

import pandas as pd
import pytest

from scfm_bench.eval import score
from scfm_bench.report import tables

from .test_score import make_run, random_labels, scoring_config


def _summary(tmp_path: Path) -> pd.DataFrame:
    ood_true, ood_pred = random_labels(seed=3)
    iid_true, iid_pred = random_labels(seed=4)
    make_run(tmp_path, ood_true, ood_pred, split="ood")
    make_run(tmp_path, [*iid_true, "e"], [*iid_pred, "a"], split="iid")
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
    assert gap["gap (IID - OOD)"] == pytest.approx(
        iid_matched["macro_f1"] - ood["macro_f1"], abs=1e-4
    )


def test_robustness_gap_refuses_mismatched_classes(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    is_matched = summary["scope"] == "ood_classes"
    summary.loc[is_matched, "classes"] = pd.Series([["a", "b"]], index=summary.index[is_matched])
    with pytest.raises(ValueError, match="different classes"):
        tables.robustness_gap(summary)


def test_render_has_every_section_and_headline_row(tmp_path: Path) -> None:
    summary = _summary(tmp_path)

    text = tables.render(summary)
    scores = tables.scores_table(summary)

    assert "## Scores on the whole test set" in text
    assert "## Robustness gap on matching classes" in text
    assert "(no rows)" in text  # no group scores in this summary
    assert scores["split"].tolist() == ["iid", "ood"]
    assert scores["k"].tolist() == ["full", "full"]


def test_few_shot_k_is_shown_as_an_integer(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    summary["k"] = pd.array([None, None, 25], dtype="Int64")  # the OOD run
    assert sorted(tables.scores_table(summary)["k"]) == ["25", "full"]
