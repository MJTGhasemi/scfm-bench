"""The Stage 9 comparison tables and the E1 to E3 rules, on rows with chosen effects."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from scfm_bench.analysis import stage9_verdicts as verdicts
from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval import stage9_tables as t9

B = 2000
SHIFT_MODELS = (*t9.BASELINES, *t9.PROBES, *t9.KNN)
V1_MODELS = (*t9.BASELINES, *t9.NEW_PROBES, *t9.NEW_KNN)
FOLD_VIEWS = tuple(t9.fold_view(f, g) for f in t9.FOLDS for g in ("donor", "tech"))
COARSE_VIEWS = tuple(v + t9.COARSE for v in (t9.D4_TECH, t9.D4_DONOR, t9.D4_BOTH))
SHIFT_VIEWS = (*t9.GROUP_VIEWS, *t9.UNIT_TWIN.values(), *FOLD_VIEWS, *COARSE_VIEWS)
V1_VIEWS = (*(t9.v1_view(d) for d in t9.V1_DATASETS), t9.D3_DONOR_UNITS)

Effect = Callable[[str, str, str], float]
Spread = Callable[[str], float]


def tech_deficit(view: str, model: str, k: str) -> float:
    """Every probe is 0.10 below B1 on technology views and level with it elsewhere; on the
    v1.0 test sets the new probes are 0.10 below B1 on D1 and 0.10 above it on D3."""
    if model not in t9.PROBES:
        return 0.0
    if view.startswith("d3-ms"):
        return 0.10
    if view == t9.v1_view("d1-pancreas") or "tech" in view:
        return -0.10
    return 0.0


def make_rows(
    effect: Effect = tech_deficit, spread: Spread = lambda view: 0.004
) -> dict[tuple[str, str, str], t9.Row]:
    """Rows of every view the tables read: point 0.8 + effect, independent normal replicates."""
    rng = np.random.default_rng(0)
    rows = {}
    cells = [(v, m, k) for v in SHIFT_VIEWS for m in SHIFT_MODELS for k in t9.KS]
    cells += [(v, t9.FT, t9.FULL) for v in SHIFT_VIEWS]
    cells += [(v, m, k) for v in V1_VIEWS for m in V1_MODELS for k in t9.KS]
    for view, model, k in cells:
        point = 0.8 + effect(view, model, k)
        reps = point + rng.normal(0, spread(view), size=B)
        rows[(view, model, k)] = t9.Row(point, reps, 5, False)
    return rows


def test_primary_holm_is_over_the_24_tests_of_each_group() -> None:
    table = t9.primary_table(make_rows())
    assert len(table) == 5 * 24
    for view, block in table.groupby("view"):
        assert len(block) == 24
        assert block["diff_p_holm"].tolist() == pytest.approx(hb.holm(block["diff_p"].tolist()))
        expected = t9.B1_BETTER if "tech" in str(view) else t9.NOT_SHOWN
        assert set(block["decision"]) == {expected}
    assert set(table.loc[table["view"] == t9.D4_BOTH, "role"]) == {"secondary"}
    assert set(table.loc[table["view"] != t9.D4_BOTH, "role"]) == {"confirmatory"}
    # Technology-level intervals exist exactly for the two technology groups.
    with_units = table.dropna(subset=["units_low"])
    assert set(with_units["view"]) == {t9.D1_TECH, t9.D4_TECH}


def test_a_d1_donor_decision_needs_the_same_sign_in_all_four_donors() -> None:
    def effect(view: str, model: str, k: str) -> float:
        if (view, model, k) == (t9.fold_view(2, "tech"), "uce-probe", t9.FULL):
            return 0.03  # ahead of B1 in the fold that held out the second donor
        return tech_deficit(view, model, k)

    table = t9.primary_table(make_rows(effect))
    tech = table[(table["view"] == t9.D1_TECH) & (table["k"] == t9.FULL)].set_index("model")
    assert tech.loc["uce-probe", "decision_cells"] == t9.B1_BETTER
    assert not tech.loc["uce-probe", "same_sign"]
    assert tech.loc["uce-probe", "decision"] == t9.NOT_SHOWN
    assert tech.loc["uce-probe", "diff_f2"] == pytest.approx(0.03)
    assert tech.loc["tf-probe", "same_sign"]
    assert tech.loc["tf-probe", "decision"] == t9.B1_BETTER
    # D4 has no donor requirement.
    d4 = table[table["view"] == t9.D4_TECH]
    assert "same_sign" not in d4.dropna(axis=1, how="all").columns
    assert (d4["decision"] == d4["decision_cells"]).all()


def test_same_sign_rule() -> None:
    assert t9.same_sign(-0.1, [-0.2, -0.01, -0.3, -0.1])
    assert t9.same_sign(0.1, [0.2, 0.01, 0.3, 0.1])
    assert not t9.same_sign(-0.1, [-0.2, 0.01, -0.3, -0.1])
    assert not t9.same_sign(-0.1, [-0.2, 0.0, -0.3, -0.1])  # zero is no sign
    assert not t9.same_sign(0.0, [0.0, 0.0, 0.0, 0.0])


def test_contrast_is_technology_minus_donor_with_independent_groups() -> None:
    rows = make_rows()
    table = t9.contrast_table(rows)
    row = table[
        (table["family"] == t9.FAMILY_D1) & (table["model"] == "uce-probe") & (table["k"] == "full")
    ].iloc[0]
    assert row["tech_diff"] == pytest.approx(-0.10)
    assert row["donor_diff"] == pytest.approx(0.0)
    assert row["contrast"] == pytest.approx(-0.10)

    def reps(view: str, model: str) -> np.ndarray:
        return rows[(view, model, "full")].reps

    by_hand = (reps(t9.D1_TECH, "uce-probe") - reps(t9.D1_TECH, t9.B1)) - (
        reps(t9.D1_DONOR, "uce-probe") - reps(t9.D1_DONOR, t9.B1)
    )
    assert row["contrast_low"] == pytest.approx(np.quantile(by_hand, 0.025))
    assert row["contrast_high"] == pytest.approx(np.quantile(by_hand, 0.975))
    assert row["contrast_p"] == pytest.approx(hb.difference(-0.10, by_hand).p)
    # Four independent sources of noise: wider than a difference on one view.
    assert row["contrast_high"] - row["contrast_low"] > 2 * 1.96 * 0.004 * 1.9
    assert row[[f"contrast_f{f}" for f in t9.FOLDS]].tolist() == pytest.approx([-0.10] * 4)


def test_only_the_eight_confirmatory_contrasts_carry_a_p_value() -> None:
    table = t9.contrast_table(make_rows())
    tested = table.dropna(subset=["contrast_p"])
    assert len(tested) == 8
    assert set(tested["role"]) == {"confirmatory"}
    assert set(tested["k"]) == {t9.FULL}
    assert sorted(set(tested["model"])) == sorted(t9.PROBES)
    for _, block in tested.groupby("family"):
        assert block["contrast_p_holm"].tolist() == pytest.approx(
            hb.holm(block["contrast_p"].tolist())
        )
    assert tested["counted"].all()
    others = table[table["role"] != "confirmatory"]
    assert others["contrast_p"].isna().all()
    assert others["counted"].isna().all()
    roles = table.groupby("role").size().to_dict()
    # Per family: 4 probes x 5 few-shot budgets + 4 kNN rows x 6 budgets; one fine-tune row.
    assert roles == {"confirmatory": 8, "secondary": 2 * (20 + 24), "exploratory": 2}
    assert set(table.loc[table["role"] == "exploratory", "model"]) == {t9.FT}


def _counted(effect: Effect, spread: Spread = lambda view: 0.004) -> pd.DataFrame:
    table = t9.contrast_table(make_rows(effect, spread))
    return table[table["role"] == "confirmatory"].set_index(["family", "model"])


def test_e1_holds_with_three_probes_and_fails_with_two() -> None:
    def three(view: str, model: str, k: str) -> float:
        return 0.0 if model == "scgpt-probe" else tech_deficit(view, model, k)

    def two(view: str, model: str, k: str) -> float:
        return 0.0 if model in ("scgpt-probe", "tf-probe") else tech_deficit(view, model, k)

    assert verdicts.e1(t9.contrast_table(make_rows())).holds
    held = verdicts.e1(t9.contrast_table(make_rows(three)))
    assert held.holds
    assert held.detail["counted"] == 3
    failed = verdicts.e1(t9.contrast_table(make_rows(two)))
    assert not failed.holds
    assert failed.detail == {
        "probes": 4,
        "counted": 2,
        "needed": 3,
        "below_zero": failed.detail["below_zero"],
        "significant_below_zero": 2,
    }


def test_e1_does_not_count_a_probe_whose_sign_differs_in_one_donor() -> None:
    def effect(view: str, model: str, k: str) -> float:
        if model in ("uce-probe", "tf-probe") and view == t9.fold_view(3, "tech"):
            return 0.02  # the contrast is above zero in the third held-out donor
        return tech_deficit(view, model, k)

    rows = _counted(effect)
    for probe in ("uce-probe", "tf-probe"):
        row = rows.loc[(t9.FAMILY_D1, probe)]
        assert row["contrast"] < 0
        assert row["contrast_p_holm"] <= t9.ALPHA
        assert not row["same_sign"]
        assert not row["counted"]
    verdict = verdicts.e1(t9.contrast_table(make_rows(effect)))
    assert not verdict.holds
    assert verdict.detail["significant_below_zero"] == 4
    assert verdict.detail["counted"] == 2
    # The same rows on D4, where there is no donor requirement, all count.
    assert verdicts.e2(t9.contrast_table(make_rows(effect))).holds


def test_a_contrast_above_zero_or_not_significant_is_not_counted() -> None:
    def above(view: str, model: str, k: str) -> float:
        return -tech_deficit(view, model, k)

    rows = _counted(above)
    assert (rows["contrast"] > 0).all()
    assert (rows["contrast_p_holm"] <= t9.ALPHA).all()
    assert not rows["counted"].any()

    noisy = _counted(tech_deficit, lambda view: 0.2)
    assert (noisy["contrast_p_holm"] > t9.ALPHA).all()
    assert not noisy["counted"].any()
    table = t9.contrast_table(make_rows(above))
    assert not verdicts.e1(table).holds
    assert not verdicts.e2(table).holds


def test_the_count_uses_holm_adjusted_p_values() -> None:
    # Every probe's contrast is below zero in all but 40 of 2,000 replicates: unadjusted
    # p = 2 * 41 / 2001, under 0.05. Holm over the four probes puts it above 0.05.
    rows = make_rows(spread=lambda view: 0.0)
    for view in (t9.D1_TECH, t9.D4_TECH):
        for model in t9.PROBES:
            row = rows[(view, model, t9.FULL)]
            reps = row.reps.copy()
            reps[:40] += 0.2
            rows[(view, model, t9.FULL)] = t9.Row(row.point, reps, 5, False)
    table = t9.contrast_table(rows)
    tested = table[table["role"] == "confirmatory"]
    assert tested["contrast_p"].tolist() == pytest.approx([2 * 41 / 2001] * 8)
    assert (tested["contrast_p"] <= t9.ALPHA).all()
    assert tested["contrast_p_holm"].tolist() == pytest.approx([4 * 2 * 41 / 2001] * 8)
    assert not tested["counted"].any()
    assert not verdicts.e1(table).holds
    assert not verdicts.e2(table).holds


def _one_borderline_row(view: str) -> dict[tuple[str, str, str], t9.Row]:
    """No noise anywhere; uce-probe at full data is 0.1 above B1 on `view` in all but 40 of
    2,000 replicates, so its unadjusted p is 2 * 41 / 2001 and every other p is 1."""

    def effect(v: str, model: str, k: str) -> float:
        return 0.1 if (v, model, k) == (view, "uce-probe", t9.FULL) else 0.0

    rows = make_rows(effect, spread=lambda v: 0.0)
    row = rows[(view, "uce-probe", t9.FULL)]
    reps = row.reps.copy()
    reps[:40] -= 0.2
    rows[(view, "uce-probe", t9.FULL)] = t9.Row(row.point, reps, 5, False)
    return rows


def test_decisions_use_holm_within_the_family_of_a_test_set() -> None:
    raw = 2 * 41 / 2001
    primary = t9.primary_table(_one_borderline_row(t9.D4_DONOR))
    row = primary[
        (primary["view"] == t9.D4_DONOR)
        & (primary["model"] == "uce-probe")
        & (primary["k"] == "full")
    ].iloc[0]
    assert row["diff_p"] == pytest.approx(raw)
    assert row["diff_p_holm"] == pytest.approx(24 * raw)
    assert row["decision"] == t9.NOT_SHOWN

    view = t9.v1_view("d1-pancreas")
    new = t9.new_model_table(_one_borderline_row(view))
    row = new[(new["view"] == view) & (new["model"] == "uce-probe") & (new["k"] == "full")].iloc[0]
    assert row["diff_p"] == pytest.approx(raw)
    assert row["diff_p_holm"] == pytest.approx(12 * raw)
    assert row["decision"] == t9.NOT_SHOWN


def test_donor_level_decisions_on_d3_use_holm_over_their_own_12_tests() -> None:
    # Over cells every new-probe comparison on D3 is clear. Over donors each of the 12 has
    # an unadjusted p of 2 * 41 / 2001; Holm makes the smallest 12 times that.
    rows = make_rows(spread=lambda view: 0.0)
    for model in t9.NEW_PROBES:
        for k in t9.KS:
            row = rows[(t9.D3_DONOR_UNITS, model, k)]
            reps = row.reps.copy()
            reps[:40] -= 0.2
            rows[(t9.D3_DONOR_UNITS, model, k)] = t9.Row(row.point, reps, 5, False)
    table = t9.new_model_table(rows)
    d3 = table[table["view"] == t9.v1_view(t9.D3)]
    assert d3["donor_p"].tolist() == pytest.approx([2 * 41 / 2001] * 12)
    assert d3["donor_p_holm"].tolist() == pytest.approx([12 * 2 * 41 / 2001] * 12)
    assert set(d3["decision_cells"]) == {t9.FM_BETTER}
    assert set(d3["donor_decision"]) == {t9.NOT_SHOWN}
    assert not verdicts.e3(table).holds


def test_e2_fails_on_d4_alone() -> None:
    def effect(view: str, model: str, k: str) -> float:
        if view.startswith(t9.FAMILY_D4) and model in ("scgpt-probe", "geneformer-probe"):
            return 0.0
        return tech_deficit(view, model, k)

    table = t9.contrast_table(make_rows(effect))
    assert verdicts.e1(table).holds
    e2 = verdicts.e2(table)
    assert not e2.holds
    assert e2.detail["counted"] == 2
    assert verdicts.claim(True, False).startswith("E1 holds and E2 does not")


def test_new_model_table_has_12_tests_per_test_set_and_donor_decisions_on_d3() -> None:
    table = t9.new_model_table(make_rows())
    assert len(table) == 4 * 12
    assert set(table["model"]) == set(t9.NEW_PROBES)
    for view, block in table.groupby("view"):
        assert block["diff_p_holm"].tolist() == pytest.approx(hb.holm(block["diff_p"].tolist()))
        if view == t9.v1_view(t9.D3):
            assert block["donor_p_holm"].tolist() == pytest.approx(
                hb.holm(block["donor_p"].tolist())
            )
            assert set(block["decision"]) == {t9.FM_BETTER}
        else:
            assert block["donor_decision"].isna().all()
    d2 = table[table["view"] == t9.v1_view("d2-immune")]
    assert set(d2["decision"]) == {t9.NOT_SHOWN}
    assert verdicts.e3(table).holds


def test_on_d3_the_donor_level_decision_is_the_reported_one() -> None:
    rows = make_rows(spread=lambda view: 0.2 if view == t9.D3_DONOR_UNITS else 0.004)
    table = t9.new_model_table(rows)
    d3 = table[table["view"] == t9.v1_view(t9.D3)]
    assert set(d3["decision_cells"]) == {t9.FM_BETTER}
    assert set(d3["donor_decision"]) == {t9.NOT_SHOWN}
    assert set(d3["decision"]) == {t9.NOT_SHOWN}
    assert (d3["donor_high"] - d3["donor_low"] > d3["diff_high"] - d3["diff_low"]).all()
    verdict = verdicts.e3(table)
    assert not verdict.holds
    assert verdict.detail["technology_side_holds"]
    assert not verdict.detail["d3_side_holds"]
    assert (verdict.detail["d3_fm_better_cells"], verdict.detail["d3_fm_better_donors"]) == (2, 0)


@pytest.mark.parametrize("view", [t9.v1_view("d1-pancreas"), t9.D4_TECH])
def test_e3_fails_if_a_new_probe_is_better_on_a_technology_test_set(view: str) -> None:
    def effect(v: str, model: str, k: str) -> float:
        return 0.05 if (v, model) == (view, "tf-probe") else tech_deficit(v, model, k)

    verdict = verdicts.e3(t9.new_model_table(make_rows(effect)))
    assert not verdict.holds
    assert not verdict.detail["technology_side_holds"]
    assert verdict.detail["technology_side_fm_better"] == 1
    assert verdict.detail["d3_side_holds"]


def test_e3_fails_if_a_new_probe_is_not_better_on_d3_and_passes_on_a_tie_elsewhere() -> None:
    def tie_on_d3(view: str, model: str, k: str) -> float:
        if view.startswith("d3-ms") and model == "uce-probe":
            return 0.0
        return tech_deficit(view, model, k)

    verdict = verdicts.e3(t9.new_model_table(make_rows(tie_on_d3)))
    assert not verdict.holds
    assert verdict.detail["technology_side_holds"]
    assert verdict.detail["d3_fm_better_cells"] == 1

    def tie_on_technology(view: str, model: str, k: str) -> float:
        if view in (t9.v1_view("d1-pancreas"), t9.D4_TECH):
            return 0.0  # "no difference shown" is not "FM better": the prediction holds
        return tech_deficit(view, model, k)

    assert verdicts.e3(t9.new_model_table(make_rows(tie_on_technology))).holds


def test_e3_uses_full_data_only() -> None:
    def effect(view: str, model: str, k: str) -> float:
        if view == t9.D4_TECH and k == "5" and model in t9.NEW_PROBES:
            return 0.08  # ahead of B1 at k=5 only
        return tech_deficit(view, model, k)

    table = t9.new_model_table(make_rows(effect))
    at_5 = table[(table["view"] == t9.D4_TECH) & (table["k"] == "5")]
    assert set(at_5["decision"]) == {t9.FM_BETTER}
    assert verdicts.e3(table).holds


def test_the_claim_rests_on_e1() -> None:
    assert "supported in blood" in verdicts.claim(True, True)
    assert "pancreas only" in verdicts.claim(True, False)
    for e2 in (True, False):
        assert "no claim about the kind of shift is made" in verdicts.claim(False, e2)
    assert "observation on D4" in verdicts.claim(False, True)
    summary = verdicts.verdicts(t9.contrast_table(make_rows()), t9.new_model_table(make_rows()))
    assert [summary[name]["holds"] for name in ("E1", "E2", "E3")] == [True, True, True]
    assert summary["claim"] == verdicts.claim(True, True)


def test_verdicts_refuse_a_table_without_the_four_probes() -> None:
    table = t9.contrast_table(make_rows())
    with pytest.raises(ValueError, match="expected one full-data row per probe"):
        verdicts.e1(table[table["model"] != "uce-probe"])
    new = t9.new_model_table(make_rows())
    with pytest.raises(ValueError, match="E3: expected 4 full-data rows"):
        verdicts.e3(new[new["view"] != t9.D4_TECH])


def test_exploratory_and_secondary_tables_have_intervals_and_no_p_value() -> None:
    rows = make_rows()
    exploratory = t9.exploratory_table(rows)
    secondary = t9.secondary_table(rows)
    by_donor = t9.by_donor_table(rows, {f: f"donor{f}" for f in t9.FOLDS})
    for table in (exploratory, secondary, by_donor):
        assert not [c for c in table.columns if c.endswith("_p") or "holm" in c or c == "decision"]
        low, high = (next(c for c in table.columns if c.endswith(s)) for s in ("_low", "_high"))
        assert (table[low] <= table[high]).all()
    counts = exploratory.groupby("analysis").size().to_dict()
    assert counts == {
        "scgpt-ft minus B1": 5,
        "coarse labels: probe minus B1": 12,
        "coarse labels: shift contrast": 4,
    }
    # Strongest baseline per (view, budget): one of the five, and the kNN rows against B1.
    assert set(secondary["comparator"]) <= set(t9.BASELINES)
    knn = secondary[secondary["comparator_kind"] == "B1"]
    assert set(knn["model"]) == set(t9.KNN)
    assert set(by_donor["held_out_donor"]) == {"donor1", "donor2", "donor3", "donor4"}
    assert len(by_donor) == 4 * 3 * (8 * 6 + 1)


def test_strongest_baseline_is_chosen_per_view_and_budget() -> None:
    def effect(view: str, model: str, k: str) -> float:
        if model == "mlp" and view == t9.D4_DONOR and k == "25":
            return 0.07
        return tech_deficit(view, model, k)

    table = t9.secondary_table(make_rows(effect))
    cell = table[
        (table["view"] == t9.D4_DONOR)
        & (table["k"] == "25")
        & (table["comparator_kind"] == "strongest baseline")
    ]
    assert set(cell["comparator"]) == {"mlp"}
    assert cell["diff"].tolist() == pytest.approx([-0.07] * 8)


def test_rows_table_reports_every_row_once() -> None:
    rows = make_rows()
    table = t9.rows_table(rows)
    assert len(table) == len(rows)
    assert not table.duplicated(["view", "model", "k"]).any()
    assert ((table["macro_f1_low"] <= table["macro_f1"]) | (table["seeds"] == 5)).all()
