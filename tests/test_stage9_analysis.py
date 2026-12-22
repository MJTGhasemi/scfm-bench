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
from scfm_bench.report import overlap
from scfm_bench.report import stage9 as report_stage9
from scfm_bench.report.stage9 import Stage9Report

from .stage9_world import COARSE, INDROP, Where, World, build_world
from .test_release import HAND_TYPED
from .test_score import scoring_config
from .test_stage9_posthoc import write_cost, write_posthoc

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


# ---- the report generator (report/stage9.py) on the two worlds ------------------------


def _report(fixture: Any, tmp_path: Path) -> Stage9Report:
    world, tables, meta = fixture
    meta = {
        **meta,
        "git_sha": "0123456789abcdef",
        "summary_check": {"rows_compared": 1234, "largest_difference": 0.0},
    }
    stage9.write_outputs(tables, meta, tmp_path / "analysis")
    write_posthoc(world, tmp_path / "analysis")
    write_cost(tmp_path / "pod", tmp_path / "analysis")
    config = scoring_config(world.config.runs_dir, test_group_datasets=["d4-pbmc"])
    wanted = [
        ("d4-pbmc", "lr", "full", 0),
        ("d4-pbmc", "uce-probe", "5", 1),
        ("d4-pbmc", t9.FT, "full", 2),
        ("d3-ms", "tf-knn", "full", 0),
        ("d3-ms", "lr", "full", 0),  # a v1.0 run: not a Stage 9 run
    ]
    scored = [row for key in wanted for row in score.score_run(world.run_dirs[key], config)]
    to_frame(scored).to_parquet(tmp_path / "summary.parquet")
    return Stage9Report(tmp_path / "analysis", tmp_path / "summary.parquet")


TEMPLATE = Path("docs/report") / report_stage9.TEMPLATE


def test_the_report_template_renders_and_states_the_verdicts_of_the_rules(
    good: Any, bad: Any, tmp_path: Path
) -> None:
    template = TEMPLATE.read_text()
    held = report_stage9.render(template, _report(good, tmp_path / "good"))
    failed = report_stage9.render(template, _report(bad, tmp_path / "bad"))
    for text in (held, failed):
        assert "{{" not in text
        assert "nan" not in text.lower().replace("tenant", "")
    for name in ("E1", "E2", "E3"):
        assert f"**{name} holds" in held
        assert f"**{name} does not hold" in failed
    assert "is made for pancreas and is described as supported in blood" in held
    assert "no claim about the kind of shift is made" in failed
    assert "Probes counted: 4 of 4" in held
    assert "Probes counted: 1 of 4" in failed
    assert "kind of shift is the better explanation" in held
    assert "not specific to technology shift" in failed
    assert "E3 fails on the technology side" in failed
    assert "E3 fails on D3" in failed
    # The failing world's D3 row shows the two decisions side by side.
    assert "| FM better | [+0.000, " in failed
    assert "commit `0123456`" in held
    # The additions made after the results were seen are marked and carry no verdict.
    assert "**This section is post hoc.**" in held
    assert "from commit `fedcba9`" in held


def test_report_facts_count_stage_9_runs_only(good: Any, tmp_path: Path) -> None:
    facts = _report(good, tmp_path).facts()
    assert facts["s9_runs_total"] == "4"
    assert facts["s9_runs_baseline"] == "1"
    assert facts["s9_runs_frozen_new_sets"] == "1"
    assert facts["s9_runs_new_models_v1"] == "1"
    assert facts["s9_runs_ft"] == "1"
    assert facts["s9_sign_test_min_p"] == "0.125"
    assert facts["s9_donor_f3"] == INDROP[2]
    assert facts["s9_cells_d1tech"] == "240"
    assert facts["s9_c_d1_uce_probe"].startswith("-0.")
    assert "s9_cp_d1_scgpt_ft" not in facts  # exploratory: no p-value to cite


def test_report_blocks_keep_exploratory_rows_free_of_p_values(good: Any, tmp_path: Path) -> None:
    report = _report(good, tmp_path)
    posthoc = ("s9_posthoc_technologies", "s9_posthoc_d1", "s9_posthoc_d1_folds", "s9_posthoc_d4")
    for name in ("s9_exploratory", "s9_secondary", "s9_contrast_secondary", "s9_by_donor"):
        header = report.blocks()[name]().splitlines()[0]
        assert " p " not in header
        assert "Holm" not in header
    for name in posthoc:
        block = report.blocks()[name]()
        assert " p " not in block.splitlines()[0]
        assert "Holm" not in block
        assert "▲" not in block  # post hoc: no decision symbol
        assert "▼" not in block
    assert "Holm p" in report.s9_contrast_d1().splitlines()[0]
    assert "same sign in all four" in report.s9_contrast_d1().splitlines()[0]
    assert "same sign in all four" not in report.s9_contrast_d4().splitlines()[0]
    with pytest.raises(KeyError, match="unknown name"):
        report_stage9.render("{{s9_no_such_block}}", report)


def test_the_stage_9_template_holds_no_hand_typed_result() -> None:
    assert HAND_TYPED.findall(TEMPLATE.read_text()) == []


def test_stage_9_overlap_marks_follow_the_plans_table() -> None:
    assert overlap.stage9_mark("geneformer-probe", t9.D1_DONOR) == overlap.PRESENT
    assert overlap.stage9_mark("geneformer-knn", t9.D4_TECH) == overlap.D4_PREPRINT
    assert overlap.stage9_mark("tf-probe", t9.D1_TECH) == overlap.MURARO
    assert overlap.stage9_mark("tf-probe", t9.fold_view(2, "tech")) == overlap.MURARO
    assert overlap.stage9_mark("tf-probe", t9.v1_view("d1-pancreas")) == overlap.MURARO
    # The inDrop donors are one study (not Muraro), and nothing was found for D2 to D4.
    for view in (t9.D1_DONOR, t9.fold_view(2, "donor"), t9.D4_TECH, t9.v1_view("d3-ms")):
        assert overlap.stage9_mark("tf-probe", view) is None
    for model in ("uce-probe", "uce-knn", "scgpt-probe", "scgpt-ft", "lr"):
        for view in (t9.D1_TECH, t9.D4_DONOR, t9.v1_view("d1-pancreas")):
            assert overlap.stage9_mark(model, view) is None


def test_the_committed_stage_9_report_is_what_the_generator_writes() -> None:
    """docs/REPORT_STAGE9.md matches its template and the committed analysis tables."""
    report = Stage9Report(Path("results/analysis_stage9"), Path("results/summary.parquet"))
    text = report_stage9.render(TEMPLATE.read_text(), report)
    assert report_stage9.OUTPUT.read_text() == text, "run make stage9-report"
    verdicts = report.verdicts
    for name in ("E1", "E2", "E3"):
        word = "holds" if verdicts[name]["holds"] else "does not hold"
        assert f"**{name} {word}" in text
