from pathlib import Path

import pytest

from scfm_bench.eval import score
from scfm_bench.report import amendment

from .test_score import make_run, random_labels, scoring_config


def _summary(root: Path, errors: int):  # type: ignore[no-untyped-def]
    y_true, _ = random_labels(seed=1, n=200)
    for seed in (0, 1):
        pred = ["d"] * (errors + 10 * seed) + y_true[errors + 10 * seed :]
        make_run(root, y_true, pred, model="lr", seed=seed)
        make_run(root, y_true, pred, model="lr", seed=seed, k=5)
    make_run(root, y_true, ["a"] * 200, dataset="other", model="lr")
    return score.build_summary(scoring_config(root))


def test_table_has_one_row_per_model_split_and_k_with_the_change_in_the_mean(
    tmp_path: Path,
) -> None:
    before, after = _summary(tmp_path / "b" / "runs", 60), _summary(tmp_path / "a" / "runs", 20)
    after = after[~((after["model"] == "lr") & after["k"].isna() & (after["seed"] == 1))]

    table = amendment.amendment_table(before, after, "toy")

    assert table[["model", "split", "k"]].to_dict("records") == [
        {"model": "lr", "split": "ood", "k": "5"},
        {"model": "lr", "split": "ood", "k": "full"},
    ]
    few = table.iloc[0]
    rows_before = before[(before["dataset"] == "toy") & (before["k"] == 5)]["macro_f1"]
    rows_after = after[(after["dataset"] == "toy") & (after["k"] == 5)]["macro_f1"]
    assert few["macro-F1 before"] == f"{rows_before.mean():.4f} ± {rows_before.std():.4f} (n=2)"
    assert few["change in mean"] == pytest.approx(rows_after.mean() - rows_before.mean(), abs=1e-4)
    assert few["change in mean"] > 0
    assert table.iloc[1]["macro-F1 after"].endswith("(n=1)")
    assert "±" not in table.iloc[1]["macro-F1 after"]


def test_update_replaces_only_the_marked_section(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(f"above\n\n{amendment.BEGIN}\nold\n{amendment.END}\n\nbelow\n")
    amendment.update_document(doc, "| new |")
    amendment.update_document(doc, "| newer |")
    assert doc.read_text() == (
        f"above\n\n{amendment.BEGIN}\n\n| newer |\n\n{amendment.END}\n\nbelow\n"
    )
    doc.write_text("no markers")
    with pytest.raises(ValueError, match="exactly one pair"):
        amendment.update_document(doc, "x")


def test_model_table_covers_every_dataset_and_markers_match_the_default(tmp_path: Path) -> None:
    before, after = _summary(tmp_path / "b" / "runs", 60), _summary(tmp_path / "a" / "runs", 20)

    table = amendment.model_amendment_table(before, after, "lr")

    assert list(table.columns[:3]) == ["dataset", "split", "k"]
    assert table[["dataset", "k"]].to_dict("records") == [
        {"dataset": "other", "k": "full"},
        {"dataset": "toy", "k": "5"},
        {"dataset": "toy", "k": "full"},
    ]
    assert amendment.model_amendment_table(before, after, "absent").empty
    assert amendment.markers("amendment-table") == (amendment.BEGIN, amendment.END)
