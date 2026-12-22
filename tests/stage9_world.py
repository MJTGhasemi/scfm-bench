"""A synthetic Stage 9 world: run directories with predictions whose errors are chosen.

Not a test module. `build_world` writes, under a temporary directory, small processed
files, frozen splits with test groups (through the real split builder) and one run
directory per (dataset, model, budget, seed) of the Stage 9 design, as the runner would.
Every model's predictions follow an error rate that the caller chooses per test segment,
so the answers of the analysis are known by construction:

  - in a segment (the cells of one donor or library within one test group), exactly
    round(rate x n) cells of each class are called the next class; which cells depends on
    the seed and on the `source` name, so two models with the same source and rate make
    identical predictions.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from scfm_bench.data.schema import BATCH_COL, DONOR_COL, LABEL_COL
from scfm_bench.eval import stage9
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.splits.build import plan_shift, shift_files
from scfm_bench.splits.files import write_frozen
from scfm_bench.splits.spec import SplitsConfig

from .conftest import splits_config
from .test_score import make_run

CLASSES = ("a", "b", "c")
INDROP = ("inDrop1", "inDrop2", "inDrop3", "inDrop4")
TECHNOLOGIES = ("celseq", "celseq2", "fluidigmc1", "smartseq2")
D4_TRAIN, D4_VAL = "pbmc1-10x-v2-a", "pbmc1-10x-v2-b"
D4_GROUPS = {
    "tech": ("pbmc1-dropseq", "pbmc1-indrops", "pbmc1-seqwell"),
    "donor": ("pbmc2-10x-v2",),
    "both": ("pbmc2-dropseq", "pbmc2-seqwell"),
}
D3_DONORS = tuple(f"ms{i:02d}" for i in range(12))
COARSE = {"b": "b or c", "c": "b or c"}
MIN_CELLS = 20
K_VALUES: dict[str, int | None] = {"5": 5, "10": 10, "25": 25, "50": 50, "100": 100, "full": None}


@dataclass(frozen=True)
class Where:
    """One test segment: `family` is d1-donor, d4-pbmc or a v1.0 dataset name."""

    family: str
    group: str
    fold: int | None
    unit: str  # the donor (D1-donor donor groups, D3) or the technology or library


# (model, segment) -> (error rate, source name)
Spec = Callable[[str, Where], tuple[float, str]]


@dataclass
class World:
    root: Path
    config: stage9.Stage9Config
    # (dataset, model, k label, seed) -> barcode -> predicted label
    predictions: dict[tuple[str, str, str, int], dict[str, str]] = field(default_factory=dict)
    truth: dict[str, dict[str, str]] = field(default_factory=dict)  # dataset -> barcode -> label
    segments: dict[str, dict[str, Where]] = field(default_factory=dict)
    run_dirs: dict[tuple[str, str, str, int], Path] = field(default_factory=dict)


def _obs(blocks: list[tuple[str, str, dict[str, int]]], prefix: str) -> pd.DataFrame:
    """obs from (donor, batch, cells per class) blocks."""
    rows = []
    for donor, batch, counts in blocks:
        for label, n in counts.items():
            rows += [
                (f"{prefix}-{batch}-{donor}-{label}{i:03d}", label, donor, batch) for i in range(n)
            ]
    frame = pd.DataFrame(rows, columns=["barcode", LABEL_COL, DONOR_COL, BATCH_COL])
    return frame.set_index("barcode")


def _write(obs: pd.DataFrame, path: Path) -> AnnData:
    adata = AnnData(
        X=sparse.csr_matrix((len(obs), 2), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(["g0", "g1"], name="gene")),
    )
    adata.write_h5ad(path)
    return adata


def d1_obs() -> pd.DataFrame:
    """Four inDrop donors (inDrop2 has only 12 cells of c) and four other technologies
    (15 cells of c each, so c is below the 20-cell rule within a technology)."""
    blocks = [
        (donor, "indrop", {"a": 40, "b": 30, "c": 12 if donor == "inDrop2" else 25})
        for donor in INDROP
    ]
    blocks += [(tech, tech, {"a": 25, "b": 20, "c": 15}) for tech in TECHNOLOGIES]
    return _obs(blocks, "d1")


def d4_obs() -> pd.DataFrame:
    counts = {"a": 30, "b": 25, "c": 25}
    libraries = [D4_TRAIN, D4_VAL, *(lib for group in D4_GROUPS.values() for lib in group)]
    return _obs([(lib.split("-")[0], lib, counts) for lib in libraries], "d4")


def _wrong(label: str) -> str:
    return CLASSES[(CLASSES.index(label) + 1) % len(CLASSES)]


def _predict(
    truth: dict[str, str], segments: dict[str, Where], model: str, seed: int, spec: Spec
) -> dict[str, str]:
    if model == t9.B0:
        return dict.fromkeys(truth, "a")
    called = dict(truth)
    by_segment: dict[tuple[Where, str], list[str]] = {}
    for barcode in sorted(truth):
        by_segment.setdefault((segments[barcode], truth[barcode]), []).append(barcode)
    for (where, label), cells in by_segment.items():
        rate, source = spec(model, where)
        salt = zlib.crc32(f"{source}|{where}|{label}".encode())
        rng = np.random.default_rng([seed, salt])
        for i in rng.permutation(len(cells))[: round(rate * len(cells))]:
            called[cells[i]] = _wrong(label)
    return called


def _freeze(config: SplitsConfig, adata: AnnData, spec_index: int) -> Path:
    spec = config.shift_splits[spec_index]
    plan = plan_shift(config, spec, adata.obs, "0" * 64)
    directory = config.splits_dir / spec.directory
    assert write_frozen(directory, shift_files(config, plan))
    return directory


def _shift_specs() -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    for i, donor in enumerate(INDROP):
        val = INDROP[(i + 1) % 4]
        specs.append(
            {
                "name": f"d1-donor-f{i + 1}",
                "dataset": "d1-pancreas",
                "directory": f"d1-donor/f{i + 1}",
                "description": "A leave-one-donor-out fold.",
                "col": DONOR_COL,
                "train": [d for d in INDROP if d not in (donor, val)],
                "val": [val],
                "test": {"donor": [donor], "tech": list(TECHNOLOGIES)},
            }
        )
    specs.append(
        {
            "name": "d4-pbmc",
            "dataset": "d4-pbmc",
            "directory": "d4-pbmc",
            "description": "Train on one library, three test groups.",
            "col": BATCH_COL,
            "train": [D4_TRAIN],
            "val": [D4_VAL],
            "test": {name: list(libs) for name, libs in D4_GROUPS.items()},
        }
    )
    return specs


def _designs() -> dict[str, list[tuple[str, str, tuple[int, ...]]]]:
    shift = list(stage9._shift_rows())
    v1 = [(m, k, stage9.SEEDS) for m in (*t9.BASELINES, *t9.NEW_PROBES, *t9.NEW_KNN) for k in t9.KS]
    out = dict.fromkeys((*stage9.FOLD_DATASETS, stage9.D4_DATASET), shift)
    out.update(dict.fromkeys(t9.V1_DATASETS, v1))
    return out


def build_world(root: Path, spec: Spec, n_resamples: int = 2000) -> World:
    """Write the world under `root` and return what was written."""
    base = splits_config(root).model_dump(mode="json")
    config = SplitsConfig.model_validate({**base, "shift_splits": _shift_specs()})
    d1, d4 = d1_obs(), d4_obs()
    d1_path, d4_path = root / "d1-pancreas.h5ad", root / "d4-pbmc.h5ad"
    d1_adata, d4_adata = _write(d1, d1_path), _write(d4, d4_path)
    d3 = _obs([(d, "10x", {"a": 12, "b": 10, "c": 8}) for d in D3_DONORS], "d3")
    d3_path = root / "d3-ms.h5ad"
    _write(d3, d3_path)
    other = {
        "d1-pancreas": _obs([("study", "celseq", {"a": 60, "b": 50, "c": 40})], "v1d1"),
        "d2-immune": _obs([("study", "10x", {"a": 60, "b": 50, "c": 40})], "v1d2"),
    }

    world = World(
        root,
        stage9.Stage9Config(
            runs_dir=root / "runs",
            out_dir=root / "analysis",
            summary_path=root / "summary.parquet",
            n_resamples=n_resamples,
            seed=20261219,
            secondary_min_test_cells_per_class=MIN_CELLS,
            coarse_labels=COARSE,
        ),
    )
    paths: dict[str, tuple[Path, Path | None]] = {}
    for i, donor in enumerate(INDROP):
        name = f"d1-donor-f{i + 1}"
        paths[name] = (d1_path, _freeze(config, d1_adata, i))
        cells = d1[(d1[DONOR_COL] == donor) | (d1[BATCH_COL] != "indrop")]
        world.truth[name] = cells[LABEL_COL].to_dict()
        world.segments[name] = {
            b: Where(
                t9.FAMILY_D1,
                "donor" if batch == "indrop" else "tech",
                i + 1,
                donor if batch == "indrop" else batch,
            )
            for b, batch in cells[BATCH_COL].items()
        }
    paths["d4-pbmc"] = (d4_path, _freeze(config, d4_adata, 4))
    group_of = {lib: name for name, libs in D4_GROUPS.items() for lib in libs}
    cells = d4[d4[BATCH_COL].isin(list(group_of))]
    world.truth["d4-pbmc"] = cells[LABEL_COL].to_dict()
    world.segments["d4-pbmc"] = {
        b: Where(t9.FAMILY_D4, group_of[batch], None, batch)
        for b, batch in cells[BATCH_COL].items()
    }
    for name, obs, path in (
        ("d1-pancreas", other["d1-pancreas"], d1_path),
        ("d2-immune", other["d2-immune"], d1_path),
        ("d3-ms", d3, d3_path),
    ):
        paths[name] = (path, None)
        world.truth[name] = obs[LABEL_COL].to_dict()
        world.segments[name] = {b: Where(name, "ood", None, d) for b, d in obs[DONOR_COL].items()}

    for dataset, design in _designs().items():
        truth, segments = world.truth[dataset], world.segments[dataset]
        # Saved in an order that mixes the groups, so nothing relies on file order.
        order = sorted(truth, key=lambda barcode: barcode[::-1])
        y_true = [truth[b] for b in order]
        path, splits_dir = paths[dataset]
        for model, k, seeds in design:
            for seed in seeds:
                called = _predict(truth, segments, model, seed, spec)
                key = (dataset, model, k, seed)
                world.predictions[key] = called
                world.run_dirs[key] = make_run(
                    world.config.runs_dir,
                    y_true,
                    [called[b] for b in order],
                    dataset=dataset,
                    model=model,
                    barcodes=order,
                    dataset_path=path,
                    splits_dir=splits_dir,
                    seed=seed,
                    k=K_VALUES[k],
                )
    return world
