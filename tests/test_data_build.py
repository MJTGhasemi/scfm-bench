"""The data build end to end on tiny local files (no network)."""

import gzip
import os
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from scfm_bench.data.build import REFERENCE_GROUP, build
from scfm_bench.data.cards import card_path
from scfm_bench.data.download import DownloadError, file_digests
from scfm_bench.data.loaders import SourceFormatError
from scfm_bench.data.manifest import read_manifest, write_manifest
from scfm_bench.data.preprocess import PreprocessError
from scfm_bench.data.schema import validate_adata
from scfm_bench.data.spec import DataConfig

GENES = [f"GENE{i}" for i in range(6)]
ENSEMBL = [f"ENSG{i:011d}" for i in range(6)]
N_PER_GROUP = 12


def _source(role: str, path: Path) -> dict[str, Any]:
    sha256, md5 = file_digests(path)
    return {
        "role": role,
        "url": f"https://example.invalid/{path.name}",
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256,
        "md5": md5,
    }


def _write_gtf(path: Path) -> None:
    path.parent.mkdir(parents=True)
    # GENE5 is left out of the annotation, so one gene stays unmapped.
    with gzip.open(path, "wt") as handle:
        for symbol, ensembl in zip(GENES[:5], ENSEMBL[:5], strict=True):
            handle.write(f'1\tx\tgene\t1\t9\t.\t+\t.\tgene_id "{ensembl}"; gene_name "{symbol}";\n')


def _write_h5ad(path: Path, rng: np.random.Generator) -> None:
    """Three technologies: integer counts, fractional count estimates, and RPKM-like."""
    path.parent.mkdir(parents=True)
    integer = rng.poisson(3.0, size=(N_PER_GROUP, 6)).astype(np.float32) + 1
    estimates = integer + 0.25
    normalized = rng.random((N_PER_GROUP, 6)).astype(np.float32)
    obs = pd.DataFrame(
        {
            "tech": ["umi"] * N_PER_GROUP + ["corrected"] * N_PER_GROUP + ["rpkm"] * N_PER_GROUP,
            "celltype": (["alpha"] * 6 + ["beta"] * 5 + ["rare"]) * 3,
        },
        index=[f"cell{i}" for i in range(3 * N_PER_GROUP)],
    )
    values = np.vstack([integer, estimates, normalized])
    adata = ad.AnnData(
        X=np.log1p(values), obs=obs, var=pd.DataFrame(index=GENES), layers={"counts": values}
    )
    adata.write_h5ad(path)


def _write_scxa(directory: Path, rng: np.random.Generator) -> dict[str, Path]:
    directory.mkdir(parents=True)
    barcodes = [f"RUN{i % 2}-BC{i}" for i in range(20)]
    values = rng.poisson(2.0, size=(6, 20)).astype(np.float64) + 1
    values[0, 0] = 0.5  # an Alevin-style fractional estimate that rounds to zero
    paths = {
        "matrix": directory / "counts.mtx.gz",
        "genes": directory / "counts.mtx_rows.gz",
        "barcodes": directory / "counts.mtx_cols.gz",
        "cell_metadata": directory / "cell_metadata.tsv",
    }
    with gzip.open(paths["matrix"], "wb") as handle:
        io.mmwrite(handle, sparse.coo_matrix(values))
    with gzip.open(paths["genes"], "wt") as handle:
        handle.writelines(f"{gene}\t{gene}\n" for gene in ENSEMBL)
    with gzip.open(paths["barcodes"], "wt") as handle:
        handle.writelines(f"{barcode}\n" for barcode in barcodes)
    metadata = pd.DataFrame(
        {
            "id": barcodes,
            "individual": [f"P{i % 2}" for i in range(20)],
            "disease": ["ms" if i % 2 else "normal" for i in range(20)],
            # The last four cells of the matrix carry no author label.
            "label": ["neuron"] * 8 + ["glia"] * 8 + [None] * 4,
        }
    )
    metadata.to_csv(paths["cell_metadata"], sep="\t", index=False)
    return paths


@pytest.fixture
def data_config(tmp_path: Path) -> DataConfig:
    rng = np.random.default_rng(0)
    data_dir = tmp_path / "data"
    gtf = data_dir / "raw" / REFERENCE_GROUP / "genes.gtf.gz"
    _write_gtf(gtf)
    h5ad = data_dir / "raw" / "tiny-h5ad" / "tiny.h5ad"
    _write_h5ad(h5ad, rng)
    scxa = _write_scxa(data_dir / "raw" / "tiny-scxa", rng)
    common = {
        "title": "Tiny fixture",
        "source_page": "https://example.invalid",
        "licence": "none (synthetic)",
        "licence_url": "https://example.invalid/licence",
        "citations": ["none"],
        "notes": ["Synthetic fixture."],
    }
    return DataConfig.model_validate(
        {
            "data_dir": data_dir,
            "gene_annotation": _source("gtf", gtf),
            "gene_annotation_label": "a test annotation",
            "min_cells_per_type": 5,
            "max_cells": 30,
            "subsample_seed": 0,
            "normalized_total_cv_max": 0.01,
            "datasets": [
                {
                    **common,
                    "name": "tiny-h5ad",
                    "loader": "scib_h5ad",
                    "sources": [_source("h5ad", h5ad)],
                    "native_gene_id": "gene_symbol",
                    "label_col": "celltype",
                    "donor_col": "tech",
                    "batch_col": "tech",
                    "count_group_col": "tech",
                    "batch_map": {"umi": "droplet", "corrected": "plate"},
                    "drop_count_groups": {"rpkm": "RPKM units"},
                },
                {
                    **common,
                    "name": "tiny-scxa",
                    "loader": "scxa_mtx",
                    "sources": [_source(role, path) for role, path in scxa.items()],
                    "native_gene_id": "ensembl_id",
                    "label_col": "label",
                    "donor_col": "individual",
                    "batch_col": "individual",
                    "count_group_col": "individual",
                    "extra_obs": {"disease": "disease"},
                },
            ],
        }
    )


def test_build_writes_schema_valid_files_manifest_and_cards(
    data_config: DataConfig, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    assert build(data_config, ["tiny-h5ad", "tiny-scxa"], docs) == ["tiny-h5ad", "tiny-scxa"]
    manifest = read_manifest(data_config.manifest_path)

    h5 = ad.read_h5ad(data_config.processed_path("tiny-h5ad"))
    validate_adata(h5)
    record = manifest.datasets["tiny-h5ad"]
    # 36 source cells: 12 RPKM cells dropped, then the two "rare" cells (1 per group).
    assert record.n_cells_source == 36
    assert record.n_cells_dropped_count_policy == 12
    assert record.dropped_cell_types == {"rare": 2}
    assert h5.n_obs == record.n_cells == 22
    assert set(h5.obs["donor"]) == {"umi", "corrected"}
    assert set(h5.obs["batch"]) == {"droplet", "plate"}
    actions = {group.group: group.action for group in record.count_groups}
    assert actions == {
        "corrected": "rounded",
        "rpkm": "dropped_configured",
        "umi": "kept_integer",
    }
    corrected = next(group for group in record.count_groups if group.group == "corrected")
    assert corrected.noninteger_share == pytest.approx(1.0)
    assert corrected.max_abs_deviation == pytest.approx(0.25)
    assert record.gene_coverage.n_with_ensembl_id == 5
    assert record.gene_coverage.n_genes == 6
    assert h5.var.loc["GENE5", "ensembl_id"] == ""
    assert h5.var.loc["GENE0", "ensembl_id"] == ENSEMBL[0]

    sx = ad.read_h5ad(data_config.processed_path("tiny-scxa"))
    validate_adata(sx)
    record = manifest.datasets["tiny-scxa"]
    assert record.n_cells_dropped_unlabelled == 4
    assert sx.n_obs == 16
    assert list(sx.var_names) == ENSEMBL
    assert sx.var["gene_symbol"].tolist() == [*GENES[:5], ""]
    assert set(sx.obs["disease"]) == {"ms", "normal"}
    assert sx.layers["counts"][0, 0] == 0  # 0.5 rounded to zero
    assert all(group.action == "rounded" for group in record.count_groups[:1])

    for name in ("tiny-h5ad", "tiny-scxa"):
        card = card_path(docs, name).read_text()
        assert f"# Data card: {name}" in card
        assert manifest.datasets[name].data_sha256 in card
        assert len(manifest.datasets[name].sources) >= 1
    assert manifest.gene_annotation is not None


def test_build_is_idempotent_and_deterministic(data_config: DataConfig, tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    build(data_config, ["tiny-h5ad"], docs)
    first = read_manifest(data_config.manifest_path).datasets["tiny-h5ad"]
    assert build(data_config, ["tiny-h5ad"], docs) == []
    assert build(data_config, ["tiny-h5ad"], docs, force=True) == ["tiny-h5ad"]
    again = read_manifest(data_config.manifest_path).datasets["tiny-h5ad"]
    assert again.data_sha256 == first.data_sha256


def _tracked_bytes(config: DataConfig, docs: Path, name: str) -> tuple[bytes, bytes]:
    return config.manifest_path.read_bytes(), card_path(docs, name).read_bytes()


def _age(path: Path, seconds: int) -> None:
    stat = path.stat()
    os.utime(path, (stat.st_atime - seconds, stat.st_mtime - seconds))


def test_rebuild_of_unchanged_content_leaves_manifest_and_card_untouched(
    data_config: DataConfig, tmp_path: Path
) -> None:
    """A fresh clone downloads and builds again: same bytes, so no tracked file changes."""
    docs = tmp_path / "docs"
    build(data_config, ["tiny-h5ad"], docs)
    before = _tracked_bytes(data_config, docs, "tiny-h5ad")
    first = read_manifest(data_config.manifest_path).datasets["tiny-h5ad"]
    # What a fresh clone looks like: the tracked manifest is there, the raw files carry a
    # new download time, the processed file is missing, and the clock has moved on.
    source = data_config.dataset("tiny-h5ad").source("h5ad")
    _age(data_config.raw_path("tiny-h5ad", source), 3600)
    _age(data_config.raw_path(REFERENCE_GROUP, data_config.gene_annotation), 3600)
    data_config.processed_path("tiny-h5ad").unlink()
    stale = first.model_copy(update={"built_at_utc": "2020-01-01T00:00:00+00:00"})
    manifest = read_manifest(data_config.manifest_path)
    manifest.datasets["tiny-h5ad"] = stale
    write_manifest(manifest, data_config.manifest_path)
    recorded = data_config.manifest_path.read_bytes()

    assert build(data_config, ["tiny-h5ad"], docs) == ["tiny-h5ad"]
    assert data_config.manifest_path.read_bytes() == recorded
    again = read_manifest(data_config.manifest_path)
    assert again.datasets["tiny-h5ad"].built_at_utc == "2020-01-01T00:00:00+00:00"
    assert again.datasets["tiny-h5ad"].sources == first.sources
    assert again.gene_annotation == manifest.gene_annotation
    assert card_path(docs, "tiny-h5ad").read_bytes() == before[1]


def test_rebuild_with_changed_content_records_a_new_build_time(
    data_config: DataConfig, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    build(data_config, ["tiny-h5ad"], docs)
    manifest = read_manifest(data_config.manifest_path)
    first = manifest.datasets["tiny-h5ad"]
    manifest.datasets["tiny-h5ad"] = first.model_copy(
        update={"built_at_utc": "2020-01-01T00:00:00+00:00"}
    )
    write_manifest(manifest, data_config.manifest_path)
    changed = data_config.model_copy(update={"min_cells_per_type": 1})
    build(changed, ["tiny-h5ad"], docs)
    again = read_manifest(changed.manifest_path).datasets["tiny-h5ad"]
    assert again.built_at_utc != "2020-01-01T00:00:00+00:00"
    assert again.sources == first.sources  # same files: download times kept


def test_changed_config_triggers_a_rebuild(data_config: DataConfig, tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    build(data_config, ["tiny-h5ad"], docs)
    changed = data_config.model_copy(update={"min_cells_per_type": 1})
    assert build(changed, ["tiny-h5ad"], docs) == ["tiny-h5ad"]
    assert read_manifest(changed.manifest_path).datasets["tiny-h5ad"].dropped_cell_types == {}


def test_corrupted_source_file_fails(data_config: DataConfig, tmp_path: Path) -> None:
    source = data_config.dataset("tiny-h5ad").source("h5ad")
    path = data_config.raw_path("tiny-h5ad", source)
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 0xFF]))
    with pytest.raises(DownloadError, match="expected sha256"):
        build(data_config, ["tiny-h5ad"], tmp_path / "docs")
    assert not data_config.processed_path("tiny-h5ad").exists()


def test_missing_source_column_fails(data_config: DataConfig, tmp_path: Path) -> None:
    spec = data_config.dataset("tiny-h5ad").model_copy(update={"label_col": "absent"})
    broken = data_config.model_copy(update={"datasets": [spec]})
    with pytest.raises(SourceFormatError, match="expected obs columns"):
        build(broken, ["tiny-h5ad"], tmp_path / "docs")


def test_unmapped_batch_value_fails(data_config: DataConfig, tmp_path: Path) -> None:
    spec = data_config.dataset("tiny-h5ad").model_copy(update={"batch_map": {"umi": "droplet"}})
    broken = data_config.model_copy(update={"datasets": [spec]})
    with pytest.raises(PreprocessError, match="missing from batch_map"):
        build(broken, ["tiny-h5ad"], tmp_path / "docs")
