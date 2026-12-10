"""The donor-level tables put the main and the donor-level intervals side by side."""

import numpy as np
import pandas as pd
import pytest

from scfm_bench.eval import donor_sensitivity as ds
from scfm_bench.eval import stage7 as s7
from scfm_bench.report.donor import DonorSensitivity

B = 2000


def _rows(spread: float, shift: float = 0.0) -> dict[tuple[str, str, str, str], s7.Row]:
    """D3 OOD rows where every foundation-model row is 0.05 above B1, with noise `spread`."""
    rng = np.random.default_rng(0)
    rows = {}
    for k in map(s7.k_label, s7.KS):
        for model in (s7.B1, *s7.FM_ALL):
            point = 0.80 + (0.05 + shift if model != s7.B1 else 0.0)
            reps = point + rng.normal(0, spread, size=B)
            rows[(ds.DATASET, "ood", k, model)] = s7.Row(point, reps, 5, False, ())
    return rows


def test_primary_table_keeps_the_main_columns_and_flags_changed_decisions() -> None:
    main = s7.primary_table(_rows(spread=0.002), datasets=(ds.DATASET,))
    assert set(main["decision"]) == {"FM better"}
    table = ds.primary_table(_rows(spread=0.2), main)  # donor-level noise swamps the lead
    assert len(table) == 24
    assert np.allclose(table["diff"], 0.05)
    assert (table["donor_high"] - table["donor_low"] > table["diff_high"] - table["diff_low"]).all()
    assert set(table["donor_decision"]) == {"no difference shown"}
    assert table["changed"].all()
    same = ds.primary_table(_rows(spread=0.002), main)
    assert not same["changed"].any()


def test_a_changed_point_estimate_is_refused() -> None:
    main = s7.primary_table(_rows(spread=0.002), datasets=(ds.DATASET,))
    with pytest.raises(ValueError, match="point estimates differ"):
        ds.primary_table(_rows(spread=0.002, shift=0.01), main)


def test_h1_table_applies_the_margin_to_both_intervals() -> None:
    main = s7.h1_table(_rows(spread=0.002), datasets=(ds.DATASET,))
    table = ds.h1_table(_rows(spread=0.002), main)
    assert table["model"].tolist() == main["model"].tolist()
    assert not table["within_margin"].any()  # a lead of 0.05 is beyond the 0.02 margin
    assert not table["donor_within_margin"].any()
    assert isinstance(table, pd.DataFrame)


def _report(changed: bool) -> DonorSensitivity:
    main = s7.primary_table(_rows(spread=0.002), datasets=(ds.DATASET,))
    primary = ds.primary_table(_rows(spread=0.2 if changed else 0.002), main)
    h1 = ds.h1_table(_rows(spread=0.002), s7.h1_table(_rows(spread=0.002), (ds.DATASET,)))
    meta = {
        "dataset": ds.DATASET,
        "n_resamples": B,
        "confidence": 0.95,
        "alpha": 0.05,
        "n_test_cells": 30,
        "test_cells_per_donor": {"a": 10, "b": 20},
        "ood_test_donors": {"d2-immune": 1},
        "ood_test_cells": {"d2-immune": 1234},
    }
    return DonorSensitivity(primary, h1, meta)


def test_report_sentences_say_what_was_found_either_way() -> None:
    same, changed = _report(changed=False), _report(changed=True)
    assert same.outcome().startswith("None of the 24 decisions changes")
    assert same.facts()["donor_decisions_d3"] == "None of the 24 decisions changes."
    assert changed.outcome().startswith("24 of the 24 decisions change under")
    assert '"FM better" becomes "no difference shown"' in changed.outcome()
    assert "H1 on D3 is unchanged: it does not hold with either interval." in same.outcome()
    assert same.single_sample("d2-immune") == "a single sample (1,234 cells)"
    assert same.design().startswith("The D3 OOD test set has 2 donors, with 10 to 20")
    assert same.table().count("\n") == 25  # header, rule and 24 rows
