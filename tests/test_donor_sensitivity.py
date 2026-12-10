"""The donor-level tables put the main and the donor-level intervals side by side."""

import numpy as np
import pandas as pd
import pytest

from scfm_bench.eval import donor_sensitivity as ds
from scfm_bench.eval import stage7 as s7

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
