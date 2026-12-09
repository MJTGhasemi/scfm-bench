"""Inputs for the Stage 7 follow-up analyses (b), (c) and (d) (docs/DECISIONS.md, Stage 7).

Usage: python -m scfm_bench.analysis.followups prepare [--out results/followups]

Writes, for each analysis run, a dataset config whose `splits_dir` holds a modified OOD
split (written with the same file format and hash check as the frozen splits) and a model
config whose grid is the one candidate the main full-data run of the same seed selected,
plus `plan.json` listing the runner commands. The runs themselves are ordinary
`scfm_bench.runner` runs; scoring is done by `eval/score.py` from their saved predictions.
No test label is read here: the subsets are drawn from training cells and their labels,
and test cells are only kept or removed by their training-side class rule (d) or not
touched at all (b).

- (b) B1 on class-balanced (min(n_c, m) cells per class) and size-matched uniform random
  subsamples of the full OOD training set, m in {250, 1000}, D1 and D2.
- (c) geneformer-knn on unit-length embeddings, D1 (frozen OOD and IID splits).
- (d) D3: (d1) cells with labels ending in "?" removed from every side; (d2) T cell and
  oligodendrocyte B kept on every side. B1, scgpt-probe, geneformer-probe.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import yaml

from scfm_bench.config import read_yaml_mapping
from scfm_bench.models.selection import single_candidate_params
from scfm_bench.provenance import RunRecord
from scfm_bench.runner import RUN_RECORD_FILE
from scfm_bench.splits.files import META_FILE, read_split, split_csv, text_sha256
from scfm_bench.splits.split import Split

logger = logging.getLogger(__name__)

SEEDS = (0, 1, 2, 3, 4)
RNG_SEED = 20261209
B_DATASETS = ("d1-pancreas", "d2-immune")
B_CAPS = (250, 1000)
D3 = "d3-ms"
D3_KEPT = ("T cell", "oligodendrocyte B")
D_MODELS = {
    "lr": ("configs/models/lr.yaml", "scratch", "main"),
    "scgpt-probe": ("configs/models/scgpt_probe.yaml", "linear_probe", "scgpt"),
    "geneformer-probe": ("configs/models/geneformer_probe.yaml", "linear_probe", "geneformer"),
}
LABEL = "cell_type"


def _obs(dataset: str) -> pd.DataFrame:
    backed = ad.read_h5ad(Path("data/processed") / f"{dataset}.h5ad", backed="r")
    try:
        obs: pd.DataFrame = backed.obs.copy()
        return obs
    finally:
        backed.file.close()


def write_split_dir(source: Path, target: Path, split: Split) -> None:
    """A splits directory holding `split` as its `ood.csv`, with a matching `splits.json`.

    The metadata is the frozen one with the OOD entry's hash and counts replaced, so the
    runner's checks (data hash, file hash, label rules) apply unchanged.
    """
    target.mkdir(parents=True, exist_ok=True)
    text = split_csv(split)
    (target / "ood.csv").write_text(text)
    meta = json.loads((source / META_FILE).read_text())
    meta["ood"].update(
        file_sha256=text_sha256(text),
        n_train=len(split.train),
        n_val=len(split.val),
        n_test=len(split.test),
    )
    (target / META_FILE).write_text(json.dumps(meta, indent=1) + "\n")


def _main_record(runs: Path, dataset: str, model: str, seed: int) -> RunRecord:
    found = sorted(runs.glob(f"{dataset}__ood__{model}__*__kfull__seed{seed}__*"))
    if len(found) != 1:
        raise ValueError(f"expected one main full-data run of {model} {dataset} seed {seed}")
    return RunRecord.model_validate_json((found[0] / RUN_RECORD_FILE).read_text())


def fixed_model(model_path: str, record: RunRecord, overrides: dict[str, Any]) -> dict[str, Any]:
    """The model config with its grid fixed at the main run's selection, plus overrides."""
    model = read_yaml_mapping(Path(model_path))
    if record.selected_params is None:
        raise ValueError(f"{record.run_id} records no selected hyperparameters")
    params = single_candidate_params(model["params"], record.selected_params)
    for dotted, value in overrides.items():
        node = params
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return {**model, "params": params}


def balanced_subsample(labels: pd.Series, cap: int, rng: np.random.Generator) -> list[str]:
    """min(n_c, cap) cells of each class, drawn without replacement."""
    chosen: list[str] = []
    for cls in sorted(labels.unique()):
        cells = sorted(labels.index[labels == cls])
        take = min(len(cells), cap)
        chosen.extend(rng.choice(cells, size=take, replace=False).tolist())
    return sorted(chosen)


def random_subsample(labels: pd.Series, size: int, rng: np.random.Generator) -> list[str]:
    """`size` cells drawn uniformly without replacement (the full set's class mix)."""
    return sorted(rng.choice(sorted(labels.index), size=size, replace=False).tolist())


class Planner:
    """Collects runner invocations and writes their config files."""

    def __init__(self, out: Path, runs: Path) -> None:
        self.out, self.runs = out, runs
        self.entries: list[dict[str, Any]] = []

    def _write(self, path: Path, data: dict[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        return path

    def add(
        self,
        analysis: str,
        name: str,
        dataset: dict[str, Any],
        model: dict[str, Any],
        *,
        regime: str,
        env: str,
        seed: int,
        split: str = "ood",
        k: int | None = None,
    ) -> None:
        base = self.out / analysis / "configs" / name
        dataset_path = self._write(base / "dataset.yaml", dataset)
        model_path = self._write(base / "model.yaml", model)
        self.entries.append(
            {
                "analysis": analysis,
                "name": name,
                "env": env,
                "dataset": str(dataset_path),
                "model": str(model_path),
                "regime": regime,
                "split": split,
                "k": k,
                "seed": seed,
                "results_dir": str(self.out / analysis / "runs"),
            }
        )


def plan_b(planner: Planner) -> None:
    for dataset in B_DATASETS:
        frozen = Path("data/splits") / dataset
        split = read_split(frozen, "ood")
        labels = _obs(dataset).loc[list(split.train), LABEL].astype(str)
        dataset_cfg = read_yaml_mapping(Path(f"configs/runs/{dataset}.dataset.yaml"))
        for seed in SEEDS:
            record = _main_record(planner.runs, dataset, "lr", seed)
            model = fixed_model("configs/models/lr.yaml", record, {})
            for cap in B_CAPS:
                rng = np.random.default_rng([RNG_SEED, seed, cap])
                balanced = balanced_subsample(labels, cap, rng)
                rand = random_subsample(labels, len(balanced), rng)
                for arm, train in (("balanced", balanced), ("random", rand)):
                    name = f"{dataset}__{arm}{cap}__seed{seed}"
                    splits_dir = planner.out / "b" / "splits" / name
                    write_split_dir(
                        frozen, splits_dir, Split(name, tuple(train), split.val, split.test)
                    )
                    planner.add(
                        "b",
                        name,
                        {**dataset_cfg, "splits_dir": str(splits_dir)},
                        {**model, "name": f"lr-{arm}{cap}"},
                        regime="scratch",
                        env="main",
                        seed=seed,
                    )


def plan_c(planner: Planner, cache_root: Path) -> None:
    dataset_cfg = read_yaml_mapping(Path("configs/runs/d1-pancreas.dataset.yaml"))
    model = read_yaml_mapping(Path("configs/models/geneformer_knn.yaml"))
    model["name"] = "geneformer-knn-unit"
    model["params"]["normalize"] = True
    model["params"]["embedding"]["cache_dir"] = str(cache_root / "geneformer_emb")
    for seed in SEEDS:
        for split, k in [("ood", None), ("iid", None), *[("ood", k) for k in (5, 10, 25, 50, 100)]]:
            planner.add(
                "c",
                f"d1-pancreas__{split}__k{k or 'full'}__seed{seed}",
                dataset_cfg,
                model,
                regime="zero_shot_knn",
                env="geneformer",
                seed=seed,
                split=split,
                k=k,
            )


def d3_variant_splits(variant: str) -> Split:
    """The D3 OOD split for a (d) variant, built from the frozen split and the OOD rule."""
    if variant not in ("noq", "keep"):
        raise ValueError(f"unknown variant {variant!r}")
    frozen = read_split(Path("data/splits") / D3, "ood")
    obs = _obs(D3)
    labels = obs[LABEL].astype(str)
    if variant == "noq":
        keep = set(labels.index[~labels.str.endswith("?")])
        return Split(
            "ood-noq",
            tuple(b for b in frozen.train if b in keep),
            tuple(b for b in frozen.val if b in keep),
            tuple(b for b in frozen.test if b in keep),
        )
    meta = json.loads((Path("data/splits") / D3 / META_FILE).read_text())["ood"]
    added = obs[labels.isin(D3_KEPT)]
    test = added.index[added[meta["test_col"]].astype(str).isin(meta["test_groups"])]
    rest = added.drop(index=test)
    val = rest.index[rest[meta["val_col"]].astype(str).isin(meta["val_groups"])]
    train = rest.index.difference(val)
    for cls in D3_KEPT:
        expected = meta["removed"][cls]
        found = {
            "train": int((labels[train] == cls).sum()),
            "val": int((labels[val] == cls).sum()),
            "test": int((labels[test] == cls).sum()),
        }
        if found != expected:
            raise ValueError(
                f"{cls}: rebuilt sides {found} differ from the frozen record {expected}"
            )
    return Split(
        "ood-keep",
        tuple(sorted({*frozen.train, *map(str, train)})),
        tuple(sorted({*frozen.val, *map(str, val)})),
        tuple(sorted({*frozen.test, *map(str, test)})),
    )


def plan_d(planner: Planner, cache_root: Path) -> None:
    frozen = Path("data/splits") / D3
    dataset_cfg = read_yaml_mapping(Path(f"configs/runs/{D3}.dataset.yaml"))
    for variant in ("noq", "keep"):
        splits_dir = planner.out / "d" / "splits" / variant
        write_split_dir(frozen, splits_dir, d3_variant_splits(variant))
        for model_name, (path, regime, env) in D_MODELS.items():
            for seed in SEEDS:
                record = _main_record(planner.runs, D3, model_name, seed)
                overrides = {}
                if model_name != "lr":
                    family = model_name.split("-")[0]
                    overrides["embedding.cache_dir"] = str(cache_root / f"{family}_emb")
                model = fixed_model(path, record, overrides)
                planner.add(
                    "d",
                    f"{variant}__{model_name}__seed{seed}",
                    {**dataset_cfg, "splits_dir": str(splits_dir)},
                    {**model, "name": f"{model_name}-{variant}"},
                    regime=regime,
                    env=env,
                    seed=seed,
                )


def copy_caches(cache_root: Path) -> None:
    """Copies of the embedding caches, so the analyses never write to the benchmark's."""
    for name in ("geneformer_emb", "scgpt_emb"):
        target = cache_root / name
        if not target.exists():
            shutil.copytree(Path("results/cache") / name, target)


def prepare(out: Path, runs: Path, cache_root: Path) -> list[dict[str, Any]]:
    copy_caches(cache_root)
    planner = Planner(out, runs)
    plan_b(planner)
    plan_c(planner, cache_root)
    plan_d(planner, cache_root)
    (out / "plan.json").write_text(json.dumps(planner.entries, indent=1) + "\n")
    return planner.entries


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare the Stage 7 follow-up runs.")
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--out", type=Path, default=Path("results/followups"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--cache-root", type=Path, default=Path("/root/followup_cache"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    entries = prepare(args.out, args.runs, args.cache_root)
    logger.info("planned %d runs", len(entries))


if __name__ == "__main__":
    main()
