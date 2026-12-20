"""Build the datasets: download, preprocess, write the manifest and the data cards.

Usage: python -m scfm_bench.data.build --config configs/data.yaml [--dataset NAME] [--force]

A dataset is skipped when its processed file exists and the manifest records the same
build config hash. Processed files are written to a temporary path and renamed.

The manifest's download and build times are the times a content was first recorded. A
source file downloaded again with the same bytes, or a dataset rebuilt into the same
record, keeps the time already in the manifest, so a build that changes no content leaves
`data/manifest.json` and the data cards byte-identical (a fresh clone stays clean).
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from anndata import AnnData

from scfm_bench.data.cards import write_card
from scfm_bench.data.download import (
    DownloadError,
    ensure_file,
    file_digests,
    manual_instructions,
)
from scfm_bench.data.genes import read_gtf_genes
from scfm_bench.data.loaders import LOADERS
from scfm_bench.data.manifest import (
    CountGroupRecord,
    DatasetRecord,
    GeneCoverageRecord,
    SourceRecord,
    read_manifest,
    write_manifest,
)
from scfm_bench.data.preprocess import PreprocessReport, preprocess
from scfm_bench.data.schema import BATCH_COL, DONOR_COL, LABEL_COL
from scfm_bench.data.spec import DataConfig, DatasetSpec, FileRole, SourceFile, load_data_config
from scfm_bench.provenance import adata_sha256

logger = logging.getLogger(__name__)

REFERENCE_GROUP = "reference"
DEFAULT_CONFIG = Path("configs/data.yaml")
DEFAULT_DOCS_DIR = Path("docs")


def _source_record(source: SourceFile, path: Path) -> SourceRecord:
    sha256, md5 = file_digests(path)
    downloaded = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(timespec="seconds")
    return SourceRecord(
        role=source.role,
        url=source.url,
        filename=source.filename,
        size_bytes=path.stat().st_size,
        sha256=sha256,
        md5=md5,
        downloaded_at_utc=downloaded,
    )


def _keep_download_time(new: SourceRecord, old: Sequence[SourceRecord]) -> SourceRecord:
    """`new` with the recorded download time of the same file content, if `old` has it."""
    for record in old:
        kept = new.model_copy(update={"downloaded_at_utc": record.downloaded_at_utc})
        if kept == record:
            return record
    return new


def _keep_times(new: DatasetRecord, old: DatasetRecord | None) -> DatasetRecord:
    """`new` with the times of `old` wherever the recorded content is unchanged.

    A source keeps its download time when every other field (hashes, size, URL) is equal.
    The build time is kept only when the whole record, sources included, is then equal.
    """
    if old is None:
        return new
    sources = [_keep_download_time(source, old.sources) for source in new.sources]
    kept = new.model_copy(update={"sources": sources, "built_at_utc": old.built_at_utc})
    return old if kept == old else new.model_copy(update={"sources": sources})


def _value_counts(column: pd.Series) -> dict[str, int]:
    return {str(name): int(size) for name, size in column.value_counts().sort_index().items()}


def _dataset_record(
    config: DataConfig,
    spec: DatasetSpec,
    adata: AnnData,
    report: PreprocessReport,
    sources: list[SourceRecord],
) -> DatasetRecord:
    return DatasetRecord(
        name=spec.name,
        title=spec.title,
        source_page=spec.source_page,
        licence=spec.licence,
        licence_url=spec.licence_url,
        citations=spec.citations,
        notes=spec.notes,
        build_sha256=config.build_sha256(spec.name),
        built_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        sources=sources,
        processed_file=config.processed_path(spec.name).as_posix(),
        data_sha256=adata_sha256(adata),
        native_gene_id=spec.native_gene_id,
        n_cells_source=report.n_cells_source,
        n_genes_source=report.n_genes_source,
        n_cells=adata.n_obs,
        n_genes=adata.n_vars,
        count_groups=[CountGroupRecord(**asdict(group)) for group in report.count_groups],
        n_cells_dropped_count_policy=report.n_cells_dropped_count_policy,
        n_cells_dropped_unlabelled=report.n_cells_dropped_unlabelled,
        n_cells_dropped_zero_counts=report.n_cells_dropped_zero_counts,
        dropped_cell_types=report.dropped_cell_types,
        n_cells_dropped_subsample=report.n_cells_dropped_subsample,
        cells_per_cell_type=_value_counts(adata.obs[LABEL_COL]),
        cells_per_donor=_value_counts(adata.obs[DONOR_COL]),
        cells_per_batch=_value_counts(adata.obs[BATCH_COL]),
        extra_obs={column: _value_counts(adata.obs[column]) for column in spec.extra_obs},
        gene_coverage=GeneCoverageRecord(
            annotation=config.gene_annotation_label, **asdict(report.gene_coverage)
        ),
    )


def build_dataset(config: DataConfig, spec: DatasetSpec, annotation: pd.DataFrame) -> DatasetRecord:
    """Download, preprocess and save one dataset; return its manifest record.

    Raises:
        DownloadError, SourceFormatError, CountPolicyError, PreprocessError, SchemaError:
            from the step that failed; nothing is written to the processed path then.
    """
    missing = [
        source
        for source in spec.sources
        if source.manual and not config.raw_path(spec.name, source).is_file()
    ]
    if missing:
        directory = config.raw_path(spec.name, missing[0]).parent
        raise DownloadError(manual_instructions(missing, directory))
    sources: list[SourceRecord] = []
    for source in spec.sources:
        path = config.raw_path(spec.name, source)
        ensure_file(source, path)
        sources.append(_source_record(source, path))

    def path_of(role: FileRole) -> Path:
        return config.raw_path(spec.name, spec.source(role))

    logger.info("load %s", spec.name)
    raw = LOADERS[spec.loader](spec, path_of)
    adata, report = preprocess(raw, spec, config, annotation)

    out = config.processed_path(spec.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    adata.write_h5ad(tmp, compression="gzip")
    os.replace(tmp, out)
    logger.info("wrote %s: %d cells, %d genes", out, adata.n_obs, adata.n_vars)
    return _dataset_record(config, spec, adata, report, sources)


def build(
    config: DataConfig, names: Sequence[str], docs_dir: Path, *, force: bool = False
) -> list[str]:
    """Build the named datasets and refresh the manifest and data cards.

    Returns:
        The names that were (re)built; the others were already up to date.
    """
    manifest = read_manifest(config.manifest_path)
    annotation_path = config.raw_path(REFERENCE_GROUP, config.gene_annotation)
    ensure_file(config.gene_annotation, annotation_path)
    recorded = [manifest.gene_annotation] if manifest.gene_annotation is not None else []
    manifest.gene_annotation = _keep_download_time(
        _source_record(config.gene_annotation, annotation_path), recorded
    )
    annotation: pd.DataFrame | None = None

    built: list[str] = []
    for name in names:
        spec = config.dataset(name)
        existing = manifest.datasets.get(name)
        up_to_date = (
            existing is not None
            and existing.build_sha256 == config.build_sha256(name)
            and config.processed_path(name).is_file()
        )
        if up_to_date and not force:
            logger.info("skip %s: processed file matches the config", name)
        else:
            if annotation is None:
                annotation = read_gtf_genes(annotation_path)
            manifest.datasets[name] = _keep_times(build_dataset(config, spec, annotation), existing)
            built.append(name)
            write_manifest(manifest, config.manifest_path)
        write_card(manifest.datasets[name], docs_dir)
    write_manifest(manifest, config.manifest_path)
    return built


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the benchmark datasets.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", action="append", help="dataset name; default is all")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = load_data_config(args.config)
    names = args.dataset or [dataset.name for dataset in config.datasets]
    built = build(config, names, args.docs_dir, force=args.force)
    logger.info("built %s; manifest at %s", built or "nothing", config.manifest_path)


if __name__ == "__main__":
    main()
