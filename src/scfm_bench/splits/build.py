"""Build the splits: propose them as a report, or freeze them to disk.

Usage:
  python -m scfm_bench.splits.build --config configs/splits.yaml --propose out.md
  python -m scfm_bench.splits.build --config configs/splits.yaml --freeze
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import pandas as pd

from scfm_bench.data.manifest import read_manifest
from scfm_bench.data.schema import LABEL_COL
from scfm_bench.splits.checks import (
    check_barcodes_known,
    check_fewshot,
    check_groups_held_out,
    check_labels_in_train,
    check_min_train_cells,
)
from scfm_bench.splits.fewshot import draw_fewshot_ranks, fewshot_shortfalls
from scfm_bench.splits.files import (
    FEWSHOT_FILE,
    META_FILE,
    FewShotRecord,
    OodRecord,
    SplitMeta,
    SplitRecord,
    fewshot_csv,
    split_csv,
    text_sha256,
    write_frozen,
)
from scfm_bench.splits.make_splits import make_iid_split, make_ood_split
from scfm_bench.splits.report import DatasetPlan, render_report
from scfm_bench.splits.spec import DatasetSplitSpec, SplitsConfig, load_splits_config
from scfm_bench.splits.split import SplitError

logger = logging.getLogger(__name__)


def plan_dataset(
    config: SplitsConfig, spec: DatasetSplitSpec, obs: pd.DataFrame, data_sha256: str
) -> DatasetPlan:
    """Build every split of one dataset in memory and run the leakage checks on them.

    Raises:
        SplitError: if a split cannot be built or breaks a leakage rule.
    """
    min_train = config.min_train_cells_per_class
    ood = make_ood_split(obs, spec.ood, min_train)
    alternatives = {
        name: make_ood_split(obs, alt, min_train, name=name)
        for name, alt in spec.alternatives.items()
    }
    iid = make_iid_split(obs, config.iid, min_train)
    for split in (ood.split, iid.split, *(alt.split for alt in alternatives.values())):
        check_barcodes_known(obs, split)
        check_labels_in_train(obs, split)
        check_min_train_cells(obs, split, min_train)
    for ood_spec, result in (
        (spec.ood, ood),
        *zip(spec.alternatives.values(), alternatives.values(), strict=True),
    ):
        check_groups_held_out(obs, result.split, ood_spec.test.col, ood_spec.val.col)
    train_labels = obs.loc[list(ood.split.train), LABEL_COL]
    max_k = max(config.fewshot.ks)
    ranks = draw_fewshot_ranks(train_labels, max_k, config.fewshot.seeds)
    check_fewshot(ranks, train_labels, max_k)
    return DatasetPlan(spec, obs, data_sha256, ood, alternatives, iid, ranks)


def plan_files(config: SplitsConfig, plan: DatasetPlan) -> dict[str, str]:
    """File name -> text of the split files of one dataset."""
    ood, iid = plan.ood, plan.iid
    texts = {
        "ood.csv": split_csv(ood.split),
        "iid.csv": split_csv(iid.split),
        FEWSHOT_FILE: fewshot_csv(plan.fewshot_ranks),
    }
    train_labels = plan.obs.loc[list(ood.split.train), LABEL_COL]
    short = fewshot_shortfalls(train_labels, config.fewshot.ks)["train cells"]
    meta = SplitMeta(
        dataset=plan.spec.name,
        data_sha256=plan.data_sha256,
        spec_sha256=config.spec_sha256(plan.spec.name),
        n_cells=len(plan.obs),
        min_train_cells_per_class=config.min_train_cells_per_class,
        iid=SplitRecord(
            file_sha256=text_sha256(texts["iid.csv"]),
            n_train=len(iid.split.train),
            n_val=len(iid.split.val),
            n_test=len(iid.split.test),
            removed=iid.removed,
        ),
        ood=OodRecord(
            file_sha256=text_sha256(texts["ood.csv"]),
            n_train=len(ood.split.train),
            n_val=len(ood.split.val),
            n_test=len(ood.split.test),
            test_col=plan.spec.ood.test.col,
            test_groups=list(ood.test_groups),
            val_col=plan.spec.ood.val.col,
            val_groups=list(ood.val_groups),
            removed=ood.removed,
        ),
        fewshot=FewShotRecord(
            file_sha256=text_sha256(texts[FEWSHOT_FILE]),
            ks=config.fewshot.ks,
            seeds=config.fewshot.seeds,
            short_classes={str(label): int(n) for label, n in short.items()},
        ),
    )
    texts[META_FILE] = meta.model_dump_json(indent=2) + "\n"
    return texts


def load_obs(config: SplitsConfig, name: str) -> tuple[pd.DataFrame, str]:
    """Read the `obs` table of a processed dataset and its data hash from the manifest.

    Raises:
        SplitError: if the dataset is not built.
    """
    path = config.processed_dir / f"{name}.h5ad"
    manifest = read_manifest(config.manifest_path)
    if not path.is_file() or name not in manifest.datasets:
        raise SplitError(f"dataset {name!r} is not built ({path}); run `make data`")
    backed = ad.read_h5ad(path, backed="r")
    try:
        obs = backed.obs.copy()
    finally:
        backed.file.close()
    return obs, manifest.datasets[name].data_sha256


def plan_all(config: SplitsConfig) -> list[DatasetPlan]:
    return [plan_dataset(config, spec, *load_obs(config, spec.name)) for spec in config.datasets]


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Propose or freeze the benchmark splits.")
    parser.add_argument("--config", type=Path, required=True, help="splits config YAML")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--propose", type=Path, metavar="REPORT", help="write only a report")
    mode.add_argument("--freeze", action="store_true", help="write split files and the doc")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_splits_config(args.config)
    plans = plan_all(config)
    if args.propose is not None:
        _write_text(args.propose, render_report(plans, config, frozen=False))
        logger.info("wrote proposal %s; no split file was written", args.propose)
        return
    for plan in plans:
        directory = config.splits_dir / plan.spec.name
        written = write_frozen(directory, plan_files(config, plan))
        logger.info("%s %s", "froze" if written else "unchanged", directory)
    _write_text(config.docs_path, render_report(plans, config, frozen=True))
    logger.info("wrote %s", config.docs_path)


if __name__ == "__main__":
    main()
