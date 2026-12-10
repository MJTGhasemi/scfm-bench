"""Fresh-clone reproducibility check (Stage 8; docs/DECISIONS.md).

Run from the root of a fresh clone, with no environment built yet:

    python3 scripts/repro_check.py run --stored <repo with stored runs>/results/runs \
        --out <where to write>/repro_check.json

It runs `make setup`, `make data` (after which the tree must still be clean), `make check`
and `make splits` (which fails if a build would change a frozen split file), then reruns
the D1 baselines for seed 0 on the OOD split (B0 at full data; B1 to B5 at full data and
every few-shot budget) and compares each prediction file with the stored run of the same
run id. Nothing is scored: the comparison reads predicted labels and probabilities only,
never the true labels.

A rerun matches when its `predictions.parquet` has the same SHA-256 as the stored run
records. When the files differ, the predicted labels and probabilities are compared so the
size of the difference is reported. The outcome is written as JSON; `make release-docs`
turns it into the README's table. The script changes no stored result and exits 0 even
when runs differ: a mismatch is a finding to report, not an error to hide.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

DATASET = "configs/runs/d1-pancreas.dataset.yaml"
MODELS = {
    "lr": "configs/models/lr.yaml",
    "pca-knn": "configs/models/pca_knn.yaml",
    "mlp": "configs/models/mlp.yaml",
    "lightgbm": "configs/models/lightgbm.yaml",
    "scvi-lr": "configs/models/scvi_lr.yaml",
}
KS = (None, 5, 10, 25, 50, 100)  # full data first: few-shot runs take its hyperparameters
STEPS = ("setup", "data", "check", "splits")
SEED = "0"
FRESH = Path("results/runs")


def _sh(command: list[str], log: Path) -> tuple[int, float]:
    start = time.monotonic()
    with log.open("a") as handle:
        handle.write(f"\n$ {' '.join(command)}\n")
        handle.flush()
        code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
    return code, time.monotonic() - start


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _runner_commands() -> list[list[str]]:
    base = ["uv", "run", "python", "-m", "scfm_bench.runner"]
    tail = ["--seed", SEED, "--split", "ood", "--results-dir", str(FRESH)]
    commands = [[*base, "--config", "configs/runs/majority_d1-pancreas.yaml", *tail]]
    for model in MODELS.values():
        for k in KS:
            command = [*base, "--dataset", DATASET, "--model", model, "--regime", "scratch", *tail]
            commands.append(command if k is None else [*command, "--k", str(k)])
    return commands


def _dirty() -> str:
    """The changed tracked or untracked paths of the clone, on one line; empty when clean."""
    status = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    return "; ".join(line.strip() for line in status.splitlines())


def run(stored: Path, out: Path, log: Path) -> None:
    """Build, check and rerun in this clone, then hand over to `compare` inside the environment."""
    if _dirty():
        sys.exit("the clone has uncommitted changes; run this from a fresh clone")
    steps = []
    for step in STEPS:
        code, seconds = _sh(["make", step], log)
        steps.append(
            {
                "step": f"make {step}",
                "result": "passed" if code == 0 else f"failed (exit {code})",
                "minutes": f"{seconds / 60:.1f}",
            }
        )
        if code != 0:
            break
        if step == "data":
            # `make data` downloads and rebuilds everything; the tracked manifest and data
            # cards must come out byte-identical, or `make baselines` would refuse to run.
            dirty = _dirty()
            steps.append(
                {
                    "step": "tree clean after make data",
                    "result": "passed" if not dirty else f"failed ({dirty})",
                    "minutes": "0.0",
                }
            )
            if dirty:
                break
    failed = []
    if all(s["result"] == "passed" for s in steps):
        for command in _runner_commands():
            code, _ = _sh(command, log)
            if code != 0:
                failed.append(" ".join(command))
    meta = {
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
        "platform": f"{platform.system()} {platform.machine()}",
        "steps": steps,
        "failed_commands": failed,
    }
    partial = out.with_suffix(".meta.json")
    partial.write_text(json.dumps(meta, indent=1))
    command = ["uv", "run", "python", __file__, "compare", "--stored", str(stored)]
    code, _ = _sh([*command, "--meta", str(partial), "--out", str(out)], log)
    if code != 0:
        sys.exit(f"the comparison failed; see {log}")


def compare(stored: Path, meta_path: Path, out: Path) -> None:
    """Compare every fresh run under results/runs with the stored run of the same id."""
    import pandas as pd  # the environment exists only after `make setup`

    runs = []
    # No directory when a build step failed: the outcome is then the step record alone.
    for fresh_dir in sorted(FRESH.iterdir()) if FRESH.is_dir() else []:
        if not (fresh_dir / "run.json").is_file():
            continue  # a failed run; its command is in `failed_commands`
        record = json.loads((fresh_dir / "run.json").read_text())
        stored_dir = stored / fresh_dir.name
        if not (stored_dir / "run.json").is_file():
            raise FileNotFoundError(f"no stored run {fresh_dir.name}: did a config hash change?")
        stored_sha = json.loads((stored_dir / "run.json").read_text())["predictions_sha256"]
        fresh_sha = _sha256(fresh_dir / "predictions.parquet")
        a = pd.read_parquet(fresh_dir / "predictions.parquet").set_index("barcode")
        b = pd.read_parquet(stored_dir / "predictions.parquet").set_index("barcode").loc[a.index]
        proba = [c for c in a.columns if c.startswith("proba__")]
        differ = int((a["y_pred"] != b["y_pred"]).sum())
        runs.append(
            {
                "run_id": fresh_dir.name,
                "model": record["model"],
                "k": "full" if record["k"] is None else str(record["k"]),
                "stored_sha256": stored_sha,
                "fresh_sha256": fresh_sha,
                "file_match": fresh_sha == stored_sha,
                "labels_match": differ == 0,
                "n_labels_differ": differ,
                "n_cells": len(a),
                "max_abs_proba_diff": float((a[proba] - b[proba]).abs().to_numpy().max()),
            }
        )
    meta = json.loads(meta_path.read_text())
    out.write_text(json.dumps({**meta, "runs": runs}, indent=1) + "\n")
    meta_path.unlink()
    matches = sum(r["file_match"] for r in runs)
    sys.stdout.write(f"{matches} of {len(runs)} prediction files identical; wrote {out}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["run", "compare"])
    parser.add_argument("--stored", type=Path, required=True, help="stored results/runs")
    parser.add_argument("--out", type=Path, required=True, help="JSON to write")
    parser.add_argument("--meta", type=Path, help="compare: the step record written by run")
    parser.add_argument("--log", type=Path, help="default: next to --out, outside the clone")
    args = parser.parse_args()
    if args.mode == "run":
        out = args.out.resolve()
        run(args.stored.resolve(), out, (args.log or out.with_suffix(".log")).resolve())
    else:
        compare(args.stored, args.meta, args.out)


if __name__ == "__main__":
    main()
