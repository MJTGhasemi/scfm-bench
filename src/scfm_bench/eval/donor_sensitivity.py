"""Donor-level sensitivity analysis on D3 (docs/DECISIONS.md, 2026-12-10; post-hoc).

Usage: python -m scfm_bench.eval.donor_sensitivity --runs results/runs --out results/analysis

The main analysis (`eval/stage7.py`) resamples seeds and individual test cells, which
treats the cells of one donor as independent. Here the D3 OOD test donors are resampled
with replacement and each drawn donor's cells are kept together (`hierarchical.
cluster_weights`); seeds are resampled with the main analysis's own seed draws. Replicates,
confidence level, p-values, Holm correction and decision rule are those of the main
analysis. It is applied to the 24 D3 primary comparisons and to the D3 rows of H1, and
written next to the main numbers so the two can be read side by side.

Like `eval/stage7.py`, this reads labels only through `eval/score.py`'s `load_run`. The
donor of a test cell is joined from the processed dataset by barcode; it is not a label.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scfm_bench.data.schema import DONOR_COL
from scfm_bench.eval import hierarchical as hb
from scfm_bench.eval import stage7 as s7
from scfm_bench.eval.score import load_run
from scfm_bench.splits.files import read_split

logger = logging.getLogger(__name__)

DATASET = "d3-ms"
# The main analysis uses streams 31 (OOD cells), 32 (IID cells) and 33 (seeds) for D3.
DONOR_STREAM = 34
# Datasets whose number of OOD test donors is reported (D1 has no donor column outside
# inDrop: its `donor` values are whole studies there).
DONOR_COUNT_DATASETS = ("d2-immune", "d3-ms")
POINT_TOLERANCE = 1e-12


def donors_of(dataset: str, barcodes: Sequence[str], data_dir: Path) -> pd.Series:
    """The donor of each barcode, in order, from the processed dataset.

    Raises:
        KeyError: if a barcode is not a cell of the dataset.
    """
    backed = ad.read_h5ad(data_dir / "processed" / f"{dataset}.h5ad", backed="r")
    try:
        donors: pd.Series = backed.obs.loc[list(barcodes), DONOR_COL].astype(str)
        return donors
    finally:
        backed.file.close()


def test_donor_counts(dataset: str, data_dir: Path) -> dict[str, int]:
    """Cells per donor in the dataset's frozen OOD test set."""
    split = read_split(data_dir / "splits" / dataset, "ood")
    counts = donors_of(dataset, split.test, data_dir).value_counts()
    return {str(donor): int(n) for donor, n in counts.sort_index().items()}


@dataclass(frozen=True)
class _Task:
    run_dirs: tuple[str, ...]
    classes: tuple[str, ...]
    clusters: np.ndarray
    n_resamples: int


def _work(task: _Task) -> list[hb.RunReplicates]:
    runs = [load_run(Path(d)) for d in task.run_dirs]
    return hb.run_replicates(
        runs,
        task.classes,
        n_resamples=task.n_resamples,
        seed=s7.SEED,
        stream=DONOR_STREAM,
        clusters=task.clusters,
    )


def donor_replicates(
    index: pd.DataFrame, clusters: np.ndarray, jobs: int, n_resamples: int
) -> dict[tuple[str, str, str], hb.RunReplicates]:
    """Donor-resampled replicates of every run in `index`, keyed like the main analysis."""
    classes = s7.ood_classes(index, DATASET)
    unique = index.drop_duplicates("sha")
    shas, dirs = unique["sha"].tolist(), unique["run_dir"].tolist()
    chunks = [slice(i, i + s7.CHUNK) for i in range(0, len(shas), s7.CHUNK)]
    out: dict[tuple[str, str, str], hb.RunReplicates] = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(_work, _Task(tuple(dirs[c]), classes, clusters, n_resamples))
            for c in chunks
        ]
        for i, (chunk, future) in enumerate(zip(chunks, futures, strict=True)):
            for sha, rep in zip(shas[chunk], future.result(), strict=True):
                out[(DATASET, "ood", sha)] = rep
            logger.info("donor replicates: task %d of %d done", i + 1, len(futures))
    return out


def _require_same_points(donor: pd.Series, main: pd.Series, what: str) -> None:
    worst = float((donor - main).abs().max())
    if not worst <= POINT_TOLERANCE:
        raise ValueError(
            f"{what}: point estimates differ from the main analysis by up to {worst:.3g}; "
            "the donor-level analysis must change intervals only"
        )


def primary_table(
    rows: dict[tuple[str, str, str, str], s7.Row], main: pd.DataFrame
) -> pd.DataFrame:
    """The 24 D3 primary comparisons: main interval and decision beside the donor-level ones.

    Raises:
        ValueError: if a point estimate differs from `main` (results/analysis/primary.parquet).
    """
    keys = ["dataset", "k", "model"]
    donor = s7.primary_table(rows, datasets=(DATASET,))
    main = main[main["dataset"] == DATASET]
    merged = main.merge(donor, on=keys, suffixes=("", "_donor"), validate="one_to_one")
    if len(merged) != len(main) or len(merged) != len(donor):
        raise ValueError("the donor-level comparisons are not the main D3 primary comparisons")
    _require_same_points(merged["diff_donor"], merged["diff"], "primary")
    out = merged[[*keys, "diff", "diff_low", "diff_high", "diff_p_holm", "decision"]].copy()
    out["donor_low"] = merged["diff_low_donor"]
    out["donor_high"] = merged["diff_high_donor"]
    out["donor_p"] = merged["diff_p_donor"]
    out["donor_p_holm"] = merged["diff_p_holm_donor"]
    out["donor_decision"] = merged["decision_donor"]
    out["changed"] = out["decision"] != out["donor_decision"]
    return out


def h1_table(rows: dict[tuple[str, str, str, str], s7.Row], main: pd.DataFrame) -> pd.DataFrame:
    """The D3 rows of H1 with the donor-level interval and the rule applied to both.

    Raises:
        ValueError: if the comparators or a point estimate differ from `main`.
    """
    donor = s7.h1_table(rows, datasets=(DATASET,))
    main = main[main["dataset"] == DATASET].reset_index(drop=True)
    if donor["model"].tolist() != main["model"].tolist():
        raise ValueError("the donor-level H1 comparators are not those of the main analysis")
    _require_same_points(donor["diff"], main["diff"], "H1")
    out = main[["dataset", "model", "role", "diff", "diff_low", "diff_high"]].copy()
    out["donor_low"], out["donor_high"] = donor["diff_low"], donor["diff_high"]
    out["within_margin"] = out["diff_high"] <= s7.H1_MARGIN
    out["donor_within_margin"] = out["donor_high"] <= s7.H1_MARGIN
    return out


def run(runs_dir: Path, analysis: Path, data_dir: Path, jobs: int, n_resamples: int) -> None:
    index = s7.index_runs(runs_dir)
    index = index[
        (index["dataset"] == DATASET)
        & (index["split"] == "ood")
        & index["model"].isin([s7.B1, *s7.FM_ALL])
    ]
    barcodes = load_run(Path(index.iloc[0]["run_dir"])).barcodes
    donors = donors_of(DATASET, barcodes, data_dir)
    names = sorted(donors.unique())
    clusters = donors.map({name: i for i, name in enumerate(names)}).to_numpy(dtype=np.int64)

    reps = donor_replicates(index, clusters, jobs, n_resamples)
    draws = {DATASET: hb.seed_draws(n_resamples, s7.SEED, s7.stream(DATASET, "seeds"))}
    rows = s7.build_rows(index, reps, draws)
    primary = primary_table(rows, pd.read_parquet(analysis / "primary.parquet"))
    h1 = h1_table(rows, pd.read_parquet(analysis / "h1.parquet"))
    primary.to_parquet(analysis / "donor_d3.parquet", index=False)
    h1.to_parquet(analysis / "donor_d3_h1.parquet", index=False)
    meta = {
        "dataset": DATASET,
        "n_resamples": n_resamples,
        "seed": s7.SEED,
        "donor_stream": DONOR_STREAM,
        "confidence": s7.CONFIDENCE,
        "alpha": s7.ALPHA,
        "n_test_cells": len(barcodes),
        "test_cells_per_donor": {name: int((donors == name).sum()) for name in names},
        "ood_test_donors": {
            d: len([n for n in test_donor_counts(d, data_dir).values() if n > 0])
            for d in DONOR_COUNT_DATASETS
        },
        "ood_test_cells": {
            d: sum(test_donor_counts(d, data_dir).values()) for d in DONOR_COUNT_DATASETS
        },
    }
    (analysis / "donor_d3_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    logger.info(
        "%d of %d decisions change under donor-level intervals",
        int(primary["changed"].sum()),
        len(primary),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="D3 donor-level sensitivity analysis.")
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n-resamples", type=int, default=s7.N_RESAMPLES)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.runs, args.out, args.data_dir, args.jobs, args.n_resamples)


if __name__ == "__main__":
    main()
