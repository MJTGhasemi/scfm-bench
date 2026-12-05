"""The reproduction check's scoring: the authors' metric convention and the doc table."""

from pathlib import Path

import pytest

from scfm_bench.repro.scgpt_ms import DOC_BEGIN, DOC_END, authors_metrics, update_doc


def test_authors_metrics_average_over_labels_in_truth_or_prediction() -> None:
    # "c" occurs only as a prediction; scikit-learn's macro average still counts it (F1 0).
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "c", "b", "b"]
    m = authors_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    # F1: a = 2/3, b = 1, c = 0 -> mean 5/9.
    assert m["macro_f1"] == pytest.approx(5 / 9)
    # precision: a = 1, b = 1, c = 0; recall: a = 1/2, b = 1, c = 0.
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1 / 2)


def test_update_doc_replaces_only_the_generated_block(tmp_path: Path) -> None:
    doc = tmp_path / "DECISIONS.md"
    doc.write_text(f"before\n{DOC_BEGIN}\nold\n{DOC_END}\nafter\n")
    update_doc("new table", doc)
    assert doc.read_text() == f"before\n{DOC_BEGIN}\n\nnew table\n\n{DOC_END}\nafter\n"
    doc.write_text("no markers")
    with pytest.raises(ValueError, match="markers"):
        update_doc("x", doc)
