"""The pilot readout's forecast: scaling the measured D1 GPU-hours to other datasets."""

from pathlib import Path

import pandas as pd
import pytest

from scfm_bench.report import pilot

needs_splits = pytest.mark.skipif(
    not all(Path(f"data/splits/{d}/ood.csv").is_file() for d in pilot.DATASETS),
    reason="needs the committed split files",
)


def _runs() -> pd.DataFrame:
    rows = []
    for model, regime in [("scgpt-knn", "R1"), ("scgpt-ft", "R3")]:
        for split, k, hours in [("ood", "full", 0.2), ("iid", "full", 0.5), ("ood", "5", 0.06)]:
            rows.append(
                {
                    "model": model,
                    "regime": regime,
                    "split": split,
                    "k": k,
                    "seed": 0,
                    "gpu_hours": hours,
                    "cost_usd": hours * 0.9,
                    "peak_memory_reserved_gb": 3.0,
                    "embed_hours": 0.01 if regime == "R1" else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _tokens(scale: float) -> dict[str, dict[str, dict[str, float]]]:
    one = {"n_train": 1, "finetune_tokens": 400.0, "embed_tokens": 900.0}
    other = {k: v * scale for k, v in one.items()}
    return {
        d: {"ood": dict(one if d == pilot.PILOT_DATASET else other)}
        | {"iid": dict(one if d == pilot.PILOT_DATASET else other)}
        for d in pilot.DATASETS
    }


@needs_splits
def test_forecast_of_the_pilot_dataset_equals_its_measured_hours() -> None:
    runs = _runs()
    table = pilot.forecast(runs, _tokens(2.0))
    d1 = table[table["dataset"] == pilot.PILOT_DATASET].set_index("regime")["gpu_hours"]
    measured = runs.groupby("regime")["gpu_hours"].sum()
    pd.testing.assert_series_equal(d1, measured.round(2), check_names=False)


@needs_splits
def test_forecast_grows_with_tokens_per_cell() -> None:
    low = pilot.forecast(_runs(), _tokens(1.0)).set_index(["dataset", "regime"])["gpu_hours"]
    high = pilot.forecast(_runs(), _tokens(2.0)).set_index(["dataset", "regime"])["gpu_hours"]
    for dataset in pilot.DATASETS:
        if dataset != pilot.PILOT_DATASET:
            assert (high.loc[dataset] > low.loc[dataset]).all()


def test_per_run_table_orders_full_data_last() -> None:
    table = pilot.per_run_table(_runs())
    r3_ood = table[(table["regime"] == "R3") & (table["split"] == "ood")]
    assert list(r3_ood["k"]) == ["5", "full"]
