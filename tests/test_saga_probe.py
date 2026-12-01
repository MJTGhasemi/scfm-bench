"""The cap rule of the saga probe, on hand-made rows."""

from pathlib import Path

import pandas as pd
import pytest

from scfm_bench.saga_probe import ProbeConfig, check_complete, decide_cap, load_probe_config, render

CAPS = (200, 500, 1000, 2000)


def _rows(scores: dict[tuple[str, float], tuple[float, ...]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "C": C,
                "max_iter": cap,
                "val_macro_f1": score,
                "n_iter": cap,
                "converged": False,
                "fit_s": 1.0,
            }
            for (dataset, C), values in scores.items()
            for cap, score in zip(CAPS, values, strict=True)
        ]
    )


def test_cap_is_kept_when_every_candidate_is_within_tolerance() -> None:
    rows = _rows({("a", 0.1): (0.900, 0.93, 0.80, 0.904), ("b", 1.0): (0.70, 0.70, 0.70, 0.70)})
    assert decide_cap(rows, current_cap=200, tolerance=0.005) == 200


def test_one_candidate_on_one_dataset_is_enough_to_raise_the_cap() -> None:
    rows = _rows({("a", 0.1): (0.90, 0.90, 0.90, 0.90), ("b", 1.0): (0.70, 0.705, 0.71, 0.709)})
    assert decide_cap(rows, current_cap=200, tolerance=0.005) == 500


def test_cap_must_qualify_on_every_dataset_and_a_lower_score_also_counts() -> None:
    rows = _rows({("a", 0.1): (0.95, 0.90, 0.90, 0.90), ("b", 1.0): (0.70, 0.72, 0.709, 0.71)})
    assert decide_cap(rows, current_cap=200, tolerance=0.005) == 1000


def test_largest_cap_is_the_fallback() -> None:
    rows = _rows({("a", 0.1): (0.5, 0.6, 0.7, 0.8)})
    assert decide_cap(rows, current_cap=200, tolerance=0.005) == 2000


def test_committed_config_loads_and_incomplete_rows_are_refused() -> None:
    config = load_probe_config(Path("configs/probes/saga_cap.yaml"))
    assert config.current_cap == 200
    assert config.tolerance == 0.005
    assert sorted(config.max_iter) == list(CAPS)
    with pytest.raises(ValueError, match="distinct probe rows"):
        check_complete(_rows({("a", 0.1): (0.5, 0.6, 0.7, 0.8)}), config)


def test_render_states_the_outcome() -> None:
    config = ProbeConfig.model_validate(
        {
            "model": "m.yaml",
            "datasets": ["a.yaml"],
            "split": "ood",
            "seed": 0,
            "l1_ratio": 1.0,
            "class_weight": None,
            "C": [0.1],
            "max_iter": list(CAPS),
            "current_cap": 200,
            "tolerance": 0.005,
            "output_dir": "out",
        }
    )
    text = render(_rows({("a", 0.1): (0.5, 0.6, 0.7, 0.8)}), config)
    assert "set the cap to 2000" in text
    assert "| a | 0.1 | 200 |" in text
