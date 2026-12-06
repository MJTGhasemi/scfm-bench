"""Compare the rerun check with the stored run (docs/DECISIONS.md, "Stage 5 after the gate").

Usage: uv run python scripts/rerun_check_report.py
Both macro-F1 values come from scorer output (`eval/score.py`): the stored run's from the
committed summary, the rerun's from results/rerun_check/summary.parquet. Pass rule, fixed
before the rerun: |rerun - stored| <= SD of test macro-F1 over the five stored seeds of
the same configuration. Exits 1 if the rule fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

STORED_SUMMARY = Path("results/summary.parquet")
RERUN_DIR = Path("results/rerun_check")
PREFIX = "d1-pancreas__ood__scgpt-ft__fine_tune__kfull__seed"


def main() -> int:
    stored = pd.read_parquet(STORED_SUMMARY)
    stored = stored[(stored["scope"] == "test") & stored["run_id"].str.startswith(PREFIX)]
    rerun = pd.read_parquet(RERUN_DIR / "summary.parquet")
    rerun = rerun[rerun["scope"] == "test"]
    (run_id,) = rerun["run_id"]
    if run_id not in set(stored["run_id"]):
        raise ValueError(f"{run_id} has no stored counterpart (config hash changed?)")
    if len(stored) != 5:
        raise ValueError(f"expected 5 stored seeds, found {len(stored)}")
    before = float(stored.loc[stored["run_id"] == run_id, "macro_f1"].iloc[0])
    after = float(rerun["macro_f1"].iloc[0])
    sd = float(stored["macro_f1"].std(ddof=1))
    rec = {
        name: json.loads((root / run_id / "run.json").read_text())
        for name, root in (("stored", Path("results/runs")), ("rerun", RERUN_DIR))
    }
    preds = {
        name: pd.read_parquet(root / run_id / "predictions.parquet")[["barcode", "y_pred"]]
        for name, root in (("stored", Path("results/runs")), ("rerun", RERUN_DIR))
    }
    joined = preds["stored"].merge(preds["rerun"], on="barcode", suffixes=("_s", "_r"))
    agree = float((joined["y_pred_s"] == joined["y_pred_r"]).mean())
    passed = abs(after - before) <= sd
    print(f"run {run_id}")
    print(f"test macro-F1 stored {before:.4f}, rerun {after:.4f}, difference {after - before:+.4f}")
    print(f"SD over the 5 stored seeds {sd:.4f} -> {'PASS' if passed else 'FAIL'}")
    print(
        f"selected candidate stored {rec['stored']['selected_params']}, "
        f"rerun {rec['rerun']['selected_params']}"
    )
    print(f"same prediction on {agree:.4f} of {len(joined)} test cells")
    rerun_rec = rec["rerun"]
    print(
        f"rerun git_dirty={rerun_rec['git_dirty']}, gpu_hours={rerun_rec['gpu']['gpu_hours']:.3f}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
