"""The Stage 9 analysis end to end, on synthetic predictions with known answers.

Two worlds of run directories (`tests/stage9_world.py`): one in which E1, E2 and E3 hold
by construction, and one in which each of them fails for a reason that is checked.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from scfm_bench.eval import score, stage9
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.eval.stage7 import index_runs
from scfm_bench.eval.summary import to_frame

from .stage9_world import COARSE, INDROP, Where, World, build_world
from .test_score import scoring_config

TECH_RATE = {"scgpt-probe": 0.30, "geneformer-probe": 0.28, "uce-probe": 0.34, "tf-probe": 0.26}


def holds(model: str, where: Where) -> tuple[float, str]:
    """B1 errs on 10% of the cells everywhere (20% on D3). Every probe matches it on donor
    groups and errs far more on technology groups; on D3 the probes err on 5%."""
    if where.family == t9.D3:
        return (0.05 if model in t9.PROBES else 0.20), model
    if model in t9.PROBES:
        return (0.10 if where.group == "donor" else TECH_RATE[model]), model
    if model in t9.KNN:
        return (0.15 if where.group == "donor" else 0.35), model
    return {t9.B1: 0.10, t9.FT: 0.08}.get(model, 0.12), model


def fails(model: str, where: Where) -> tuple[float, str]:
    """Each prediction fails for its own reason (see the tests below)."""
    copies_b1 = model in ("scgpt-probe", "geneformer-probe")
    if where.family in (t9.FAMILY_D1, t9.FAMILY_D4) and copies_b1:
        return holds(t9.B1, where)  # identical to B1: the contrast is exactly zero
    if where.family == t9.FAMILY_D1 and model == "uce-probe":
        if where.fold == 3:  # this fold's model is better on technology than on its donor
            return (0.02 if where.group == "tech" else 0.40), model
        return (0.40 if where.group == "tech" else 0.10), model
    if where.family == t9.FAMILY_D4 and model == "uce-probe":
        return (0.02 if where.group == "tech" else 0.35), model  # contrast above zero
    if where.family == "d1-pancreas" and model == "uce-probe":
        return 0.02, model  # better than B1 on a technology-shift test set
    if where.family == t9.D3:
        b1 = (0.60 if where.unit == "ms00" else 0.20), t9.B1
        if model == t9.B1:
            return b1
        if model == "tf-probe":  # B1's predictions, but all of donor ms00 right
            return (0.0, model) if where.unit == "ms00" else b1
    return holds(model, where)


@pytest.fixture(scope="module")
def good(tmp_path_factory: pytest.TempPathFactory) -> tuple[World, dict[str, pd.DataFrame], Any]:
    world = build_world(tmp_path_factory.mktemp("holds"), holds)
    tables, meta = stage9.analyse(world.config, jobs=1, check_summary=False)
    return world, tables, meta


@pytest.fixture(scope="module")
def bad(tmp_path_factory: pytest.TempPathFactory) -> tuple[World, dict[str, pd.DataFrame], Any]:
    world = build_world(tmp_path_factory.mktemp("fails"), fails)
    tables, meta = stage9.analyse(world.config, jobs=1, check_summary=False)
    return world, tables, meta


def _cells(world: World, dataset: str, group: str, unit: str | None = None) -> list[str]:
    return sorted(
        b
        for b, where in world.segments[dataset].items()
        if where.group == group and (unit is None or where.unit == unit)
    )


def _f1(true: list[str], pred: list[str], classes: list[str]) -> float:
    return float(sk.f1_score(true, pred, labels=classes, average="macro"))


def _expected(
    world: World,
    parts: list[tuple[str, list[str]]],
    model: str,
    k: str,
    classes: list[str],
    merge: dict[str, str] | None = None,
) -> float:
    """Seed mean of macro-F1 over the concatenated predictions of `parts` (dataset, cells)."""
    merge = merge or {}
    scores = []
    for seed in stage9.SEEDS:
        true = [world.truth[d][b] for d, cells in parts for b in cells]
        pred = [world.predictions[(d, model, k, seed)][b] for d, cells in parts for b in cells]
        scores.append(
            _f1([merge.get(x, x) for x in true], [merge.get(x, x) for x in pred], classes)
        )
    return float(np.mean(scores))


def _point(tables: dict[str, pd.DataFrame], view: str, model: str, k: str) -> float:
    rows = tables["rows"]
    match = rows[(rows["view"] == view) & (rows["model"] == model) & (rows["k"] == k)]
    assert len(match) == 1
    return float(match.iloc[0]["macro_f1"])


ABC = ["a", "b", "c"]
FOLDS = [f"d1-donor-f{f}" for f in t9.FOLDS]


def test_pooled_donor_and_stacked_technology_scores_match_scikit_learn(good: Any) -> None:
    world, tables, _ = good
    for model, k in (("lr", "full"), ("uce-probe", "25"), ("scgpt-knn", "full")):
        pooled = [(d, _cells(world, d, "donor")) for d in FOLDS]
        assert _point(tables, t9.D1_DONOR, model, k) == pytest.approx(
            _expected(world, pooled, model, k, ABC)
        )
        stacked = [(d, _cells(world, d, "tech")) for d in FOLDS]
        assert _point(tables, t9.D1_TECH, model, k) == pytest.approx(
            _expected(world, stacked, model, k, ABC)
        )
        # The technology-level twin has the same point estimate.
        assert _point(tables, t9.D1_TECH_UNITS, model, k) == pytest.approx(
            _point(tables, t9.D1_TECH, model, k)
        )


def test_per_fold_and_per_technology_scores_use_the_20_cell_rule(good: Any) -> None:
    world, tables, _ = good
    views = tables["views"].set_index("view")
    # inDrop2 has 12 cells of c: fold 2's donor score averages over a and b only.
    assert list(views.loc[t9.fold_view(2, "donor"), "classes"]) == ["a", "b"]
    assert list(views.loc[t9.fold_view(1, "donor"), "classes"]) == ABC
    assert list(views.loc[t9.D1_DONOR, "classes"]) == ABC  # pooled: every class with support
    fold2 = [("d1-donor-f2", _cells(world, "d1-donor-f2", "donor"))]
    assert _point(tables, t9.fold_view(2, "donor"), "tf-probe", "full") == pytest.approx(
        _expected(world, fold2, "tf-probe", "full", ["a", "b"])
    )
    # A technology has 15 cells of c; its score stacks the four folds over a and b.
    celseq = [(d, _cells(world, d, "tech", "celseq")) for d in FOLDS]
    assert list(views.loc[f"{t9.D1_TECH}/celseq", "classes"]) == ["a", "b"]
    assert views.loc[f"{t9.D1_TECH}/celseq", "n_predictions"] == 4 * 60
    assert _point(tables, f"{t9.D1_TECH}/celseq", "lr", "full") == pytest.approx(
        _expected(world, celseq, "lr", "full", ["a", "b"])
    )


def test_d4_groups_and_coarse_labels_match_scikit_learn(good: Any) -> None:
    world, tables, _ = good
    for group, view in (("tech", t9.D4_TECH), ("donor", t9.D4_DONOR), ("both", t9.D4_BOTH)):
        cells = [("d4-pbmc", _cells(world, "d4-pbmc", group))]
        assert _point(tables, view, "geneformer-probe", "10") == pytest.approx(
            _expected(world, cells, "geneformer-probe", "10", ABC)
        )
        assert _point(tables, view + t9.COARSE, "geneformer-probe", "full") == pytest.approx(
            _expected(world, cells, "geneformer-probe", "full", ["a", "b or c"], COARSE)
        )
    views = tables["views"].set_index("view")
    assert views.loc[t9.D4_TECH_UNITS, "n_clusters"] == 3
    assert views.loc[t9.D3_DONOR_UNITS, "n_clusters"] == 12
    assert views["cell_stream"].is_unique


def test_the_contrast_is_built_from_those_scores(good: Any) -> None:
    world, tables, _ = good
    contrast = tables["contrast"]
    row = contrast[
        (contrast["family"] == t9.FAMILY_D1)
        & (contrast["model"] == "uce-probe")
        & (contrast["k"] == "full")
    ].iloc[0]
    tech = [(d, _cells(world, d, "tech")) for d in FOLDS]
    donor = [(d, _cells(world, d, "donor")) for d in FOLDS]

    def diff(parts: list[tuple[str, list[str]]]) -> float:
        return _expected(world, parts, "uce-probe", "full", ABC) - _expected(
            world, parts, "lr", "full", ABC
        )

    assert row["tech_diff"] == pytest.approx(diff(tech))
    assert row["donor_diff"] == pytest.approx(diff(donor))
    assert row["contrast"] == pytest.approx(diff(tech) - diff(donor))
    assert row["contrast_low"] < row["contrast"] < row["contrast_high"] < 0
    # Per held-out donor: fold 3's models on fold 3's two groups, classes by the 20-cell rule.
    f3_tech = [("d1-donor-f3", _cells(world, "d1-donor-f3", "tech"))]
    f3_donor = [("d1-donor-f3", _cells(world, "d1-donor-f3", "donor"))]
    assert row["contrast_f3"] == pytest.approx(diff(f3_tech) - diff(f3_donor))
    by_donor = tables["by_donor"]
    assert by_donor.loc[by_donor["fold"] == 3, "held_out_donor"].unique().tolist() == [INDROP[2]]


def test_all_three_predictions_hold_in_the_world_built_for_them(good: Any) -> None:
    _, tables, meta = good
    verdicts = meta["verdicts"]
    assert verdicts["E1"] == {
        "holds": True,
        "probes": 4,
        "counted": 4,
        "needed": 3,
        "below_zero": 4,
        "significant_below_zero": 4,
    }
    assert verdicts["E2"]["holds"]
    assert verdicts["E2"]["counted"] == 4
    assert verdicts["E3"]["holds"]
    assert verdicts["claim"].startswith("E1 holds and E2 holds")
    primary = tables["primary"]
    full = primary[primary["k"] == "full"].set_index(["view", "model"])["decision"]
    assert set(full.loc[t9.D1_TECH]) == {t9.B1_BETTER}
    assert set(full.loc[t9.D1_DONOR]) == {t9.NOT_SHOWN}
    assert set(full.loc[t9.D4_TECH]) == {t9.B1_BETTER}
    new = tables["new_models"]
    d3 = new[(new["view"] == t9.v1_view(t9.D3)) & (new["k"] == "full")]
    assert set(d3["decision_cells"]) == set(d3["donor_decision"]) == {t9.FM_BETTER}


def test_e1_fails_and_the_table_says_why(bad: Any) -> None:
    _, tables, meta = bad
    e1 = meta["verdicts"]["E1"]
    assert not e1["holds"]
    assert e1["counted"] == 1
    contrast = tables["contrast"]
    rows = contrast[
        (contrast["family"] == t9.FAMILY_D1) & (contrast["role"] == "confirmatory")
    ].set_index("model")
    # Two probes predict exactly what B1 predicts: contrast zero, p of 1.
    for copy in ("scgpt-probe", "geneformer-probe"):
        assert rows.loc[copy, "contrast"] == 0.0
        assert rows.loc[copy, "contrast_p"] == 1.0
        assert not rows.loc[copy, "counted"]
    # One probe is significantly below zero overall but above zero in one held-out donor.
    uce = rows.loc["uce-probe"]
    assert uce["contrast"] < 0
    assert uce["contrast_p_holm"] <= t9.ALPHA
    assert uce["contrast_f3"] > 0
    assert max(uce["contrast_f1"], uce["contrast_f2"], uce["contrast_f4"]) < 0
    assert not uce["same_sign"]
    assert not uce["counted"]
    assert rows.loc["tf-probe", "counted"]
    assert "no claim about the kind of shift is made" in meta["verdicts"]["claim"]


def test_e2_fails_and_the_table_says_why(bad: Any) -> None:
    _, tables, meta = bad
    e2 = meta["verdicts"]["E2"]
    assert not e2["holds"]
    assert (e2["counted"], e2["below_zero"]) == (1, 1)
    contrast = tables["contrast"]
    rows = contrast[
        (contrast["family"] == t9.FAMILY_D4) & (contrast["role"] == "confirmatory")
    ].set_index("model")
    uce = rows.loc["uce-probe"]  # significantly above zero: the wrong direction
    assert uce["contrast"] > 0
    assert uce["contrast_p_holm"] <= t9.ALPHA
    assert not uce["counted"]
    assert rows["counted"].to_dict() == {
        "scgpt-probe": False,
        "geneformer-probe": False,
        "uce-probe": False,
        "tf-probe": True,
    }


def test_e3_fails_on_both_sides_and_the_table_says_why(bad: Any) -> None:
    _, tables, meta = bad
    e3 = meta["verdicts"]["E3"]
    assert not e3["holds"]
    assert not e3["technology_side_holds"]
    # uce-probe errs on 2% of the cells of both technology-shift test sets, B1 on 10%.
    assert e3["technology_side_fm_better"] == 2
    assert not e3["d3_side_holds"]
    assert (e3["d3_fm_better_cells"], e3["d3_fm_better_donors"]) == (2, 1)
    new = tables["new_models"]
    full = new[new["k"] == "full"].set_index(["view", "model"])
    assert full.loc[(t9.v1_view("d1-pancreas"), "uce-probe"), "decision"] == t9.FM_BETTER
    assert full.loc[(t9.D4_TECH, "uce-probe"), "decision"] == t9.FM_BETTER
    assert full.loc[(t9.D4_TECH, "tf-probe"), "decision"] == t9.B1_BETTER
    # tf-probe beats B1 in one D3 donor only: clear over cells, not shown over donors.
    tf = full.loc[(t9.v1_view(t9.D3), "tf-probe")]
    assert tf["decision_cells"] == t9.FM_BETTER
    assert tf["donor_decision"] == t9.NOT_SHOWN
    assert tf["decision"] == t9.NOT_SHOWN
    assert tf["donor_low"] == 0.0  # replicates without that donor show no difference at all
    assert full.loc[(t9.v1_view(t9.D3), "uce-probe"), "decision"] == t9.FM_BETTER


def test_exploratory_rows_carry_no_p_value(good: Any) -> None:
    _, tables, _ = good
    contrast = tables["contrast"]
    exploratory = contrast[contrast["role"] == "exploratory"]
    assert exploratory["model"].tolist() == [t9.FT, t9.FT]
    assert exploratory["contrast_p"].isna().all()
    assert exploratory["contrast_low"].notna().all()
    assert not [c for c in tables["exploratory"].columns if c.endswith("_p") or "holm" in c]
    assert t9.FT not in set(tables["primary"]["model"]) | set(tables["new_models"]["model"])


def test_rows_mark_single_seed_and_identical_seeds(good: Any) -> None:
    _, tables, _ = good
    rows = tables["rows"]
    majority = rows[rows["model"] == t9.B0]
    assert set(majority["seeds"]) == {1}
    assert majority["deterministic"].all()
    assert not rows.loc[rows["model"] == "lr", "deterministic"].any()
    assert set(rows.loc[rows["model"] == t9.FT, "k"]) == {"full"}


def test_seed_means_equal_the_scorers(good: Any) -> None:
    world, tables, _ = good
    config = scoring_config(world.config.runs_dir, test_group_datasets=["d4-pbmc"])
    scored = []
    for (dataset, model, _k, _seed), run_dir in world.run_dirs.items():
        if dataset in ("d4-pbmc", "d3-ms") and model in ("lr", "uce-probe"):
            scored.extend(score.score_run(run_dir, config))
    summary = to_frame(scored)
    rows = tables["rows"]
    rows = rows[
        rows["model"].isin(["lr", "uce-probe"])
        & rows["view"].isin([t9.D4_TECH, t9.D4_DONOR, t9.D4_BOTH, t9.v1_view(t9.D3)])
    ]
    check = stage9.summary_check(rows, summary)
    assert check["rows_compared"] == 2 * 6 * 4
    assert check["largest_difference"] < 1e-12
    shifted = summary.assign(macro_f1=summary["macro_f1"] + 1e-6)
    with pytest.raises(ValueError, match="seed means differ from the summary"):
        stage9.summary_check(rows, shifted)
    with pytest.raises(ValueError, match="no summary row"):
        stage9.summary_check(rows, summary[summary["model"] == "lr"])


def test_a_missing_run_stops_the_analysis(good: Any) -> None:
    world, _, _ = good
    index = index_runs(world.config.runs_dir)
    gone = index[
        ~(
            (index["dataset"] == "d1-donor-f2")
            & (index["model"] == "tf-probe")
            & (index["seed"] == 3)
        )
    ]
    with pytest.raises(
        ValueError, match="expected one complete OOD run of tf-probe on d1-donor-f2"
    ):
        stage9.run_dirs_of(gone, stage9.FOLD_DATASETS, "tf-probe", "full", 3)
    assert len(stage9.run_dirs_of(index, stage9.FOLD_DATASETS, "tf-probe", "full", 3)) == 4


def test_coarse_labels_must_be_labels_of_d4(good: Any) -> None:
    world, _, _ = good
    index = index_runs(world.config.runs_dir)
    reference = stage9._reference(index, "d4-pbmc")
    with pytest.raises(ValueError, match="coarse_labels names labels"):
        stage9.d4_family(reference, 20, {"no such label": "x"})


def test_outputs_are_written_and_the_cli_refuses_uncommitted_code(
    good: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, tables, meta = good
    stage9.write_outputs(tables, meta, tmp_path / "out")
    written = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert written["verdicts"]["E1"]["holds"] is True
    assert written["seed"] == 20261219
    back = pd.read_parquet(tmp_path / "out" / "contrast.parquet")
    assert len(back) == len(tables["contrast"])
    monkeypatch.setattr(stage9, "git_state", lambda: ("abc", True))
    with pytest.raises(SystemExit, match="committed code only"):
        stage9.main(["--config", "configs/stage9_analysis.yaml"])


def test_the_committed_config_is_the_plans() -> None:
    config = stage9.load_config(Path("configs/stage9_analysis.yaml"))
    assert (config.n_resamples, config.seed) == (10_000, 20261219)
    assert config.secondary_min_test_cells_per_class == 20
    assert (t9.CONFIDENCE, t9.ALPHA, t9.MIN_COUNTED) == (0.95, 0.05, 3)
    merged = {}
    for label, group in config.coarse_labels.items():
        merged.setdefault(group, set()).add(label)
    assert sorted(map(sorted, merged.values())) == [
        ["CD14+ monocyte", "CD16+ monocyte", "Dendritic cell"],
        ["Cytotoxic T cell", "Natural killer cell"],
    ]


def test_streams_are_distinct_and_stable() -> None:
    assert stage9.stream_of("cells:d4-pbmc/tech") == stage9.stream_of("cells:d4-pbmc/tech")
    names = ["cells:d4-pbmc/tech", "cells:d4-pbmc/donor", "seeds:d4-pbmc", "seeds:d1-donor"]
    assert len({stage9.stream_of(n) for n in names}) == 4
