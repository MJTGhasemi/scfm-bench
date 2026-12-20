"""The SCP424 loader and manual source files, on tiny local files (no network)."""

import gzip
import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from scfm_bench.data import download
from scfm_bench.data.build import REFERENCE_GROUP, build
from scfm_bench.data.download import DownloadError, file_digests
from scfm_bench.data.loaders import SourceFormatError
from scfm_bench.data.manifest import read_manifest
from scfm_bench.data.schema import validate_adata
from scfm_bench.data.spec import DataConfig, load_data_config

REPO_ROOT = Path(__file__).resolve().parents[1]
NAME = "tiny-ding"
GENES = [f"ENSG{i:011d}_SYM{i}" for i in range(5)]
# Two UMI libraries of 12 cells each, then 8 cells of a method that has read counts only.
UMI_CELLS = [f"pbmc1_UMI_{i}" for i in range(12)] + [f"pbmc2_UMI_{i}" for i in range(12)]
READ_ONLY = [f"pbmc1_FULL_Cell_{i}" for i in range(8)]
READ_CELLS = [*READ_ONLY, *UMI_CELLS]
FILES = {
    "labels": "meta.txt",
    "umi_matrix": "counts.umi.txt.gz",
    "umi_cells": "cells.umi.txt",
    "umi_genes": "genes.umi.txt",
    "read_matrix": "counts.read.txt.gz",
    "read_cells": "cells.read.txt",
    "read_genes": "genes.read.txt",
    "count_metadata": "meta.counts.txt",
    "name_map": "map.txt",
    "readme": "README.docx",
}


def _method(cell: str) -> str:
    return "Full length" if "_FULL_" in cell else "Droplet V1"


def _write_mtx(path: Path, values: np.ndarray) -> None:
    with gzip.open(path, "wb") as handle:
        io.mmwrite(handle, sparse.coo_matrix(values), field="integer")


def _write_sources(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Write the ten files; return the (genes x cells) UMI and read values."""
    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    umi = rng.poisson(2.0, size=(len(GENES), len(UMI_CELLS))) + 1
    read = rng.poisson(40.0, size=(len(GENES), len(READ_CELLS))) + 1
    _write_mtx(directory / FILES["umi_matrix"], umi)
    _write_mtx(directory / FILES["read_matrix"], read)
    for role, names in (("umi_cells", UMI_CELLS), ("read_cells", READ_CELLS)):
        (directory / FILES[role]).write_text("\n".join(names) + "\n")
    for role in ("umi_genes", "read_genes"):
        (directory / FILES[role]).write_text("\n".join(GENES) + "\n")
    pd.DataFrame(
        {
            "Name": READ_CELLS,
            "Experiment": [cell.split("_")[0] for cell in READ_CELLS],
            "Method": [_method(cell) for cell in READ_CELLS],
            "CBC": "NA",
        }
    ).to_csv(directory / FILES["count_metadata"], sep="\t", index=False)
    pd.DataFrame(
        {"Names_TPM": READ_CELLS, "Names_Counts": [f"old_{c}" for c in READ_CELLS]}
    ).to_csv(directory / FILES["name_map"], sep="\t", index=False)
    # Two cells per library carry no label; the label table spells the methods its own way.
    labelled = [c for c in READ_CELLS if int(c.rsplit("_", 1)[1]) >= 2]
    rows = [
        "\t".join(
            ["NAME", "nGene", "nUMI", "percent.mito", "Cluster", "CellType", "Experiment", "Method"]
        ),
        "\t".join(["TYPE", "numeric", "numeric", "numeric", "group", "group", "group", "group"]),
    ]
    for cell in labelled:
        number = int(cell.rsplit("_", 1)[1])
        label = "B cell" if number % 2 else "T cell"
        method = "Full-length" if "_FULL_" in cell else "Droplet (v1)"
        rows.append("\t".join([cell, "5", "9", "0.1", "0", label, cell.split("_")[0], method]))
    (directory / FILES["labels"]).write_text("\n".join(rows) + "\n")
    (directory / FILES["readme"]).write_bytes(b"not parsed")
    return umi, read


def _config(tmp_path: Path, directory: Path) -> DataConfig:
    gtf = tmp_path / "data" / "raw" / REFERENCE_GROUP / "genes.gtf.gz"
    gtf.parent.mkdir(parents=True)
    with gzip.open(gtf, "wt") as handle:
        for gene in GENES[:4]:  # the last gene is not in the annotation
            ensembl, symbol = gene.split("_")
            handle.write(f'1\tx\tgene\t1\t9\t.\t+\t.\tgene_id "{ensembl}"; gene_name "{symbol}";\n')

    def source(role: str, path: Path, manual: bool) -> dict[str, Any]:
        sha256, md5 = file_digests(path)
        return {
            "role": role,
            "url": "https://example.invalid/study",
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256,
            "md5": md5,
            "manual": manual,
        }

    return DataConfig.model_validate(
        {
            "data_dir": tmp_path / "data",
            "gene_annotation": source("gtf", gtf, False),
            "gene_annotation_label": "a test annotation",
            "min_cells_per_type": 5,
            "max_cells": 100,
            "subsample_seed": 0,
            "normalized_total_cv_max": 0.01,
            "datasets": [
                {
                    "name": NAME,
                    "title": "Tiny fixture",
                    "loader": "scp_ding",
                    "source_page": "https://example.invalid/study",
                    "licence": "none (synthetic)",
                    "licence_url": "https://example.invalid/licence",
                    "citations": ["none"],
                    "sources": [source(r, directory / f, True) for r, f in FILES.items()],
                    "native_gene_id": "ensembl_id",
                    "label_col": "CellType",
                    "donor_col": "Experiment",
                    "batch_col": "Library",
                    "count_group_col": "Library",
                    "batch_map": {
                        "pbmc1 Droplet V1": "p1-droplet",
                        "pbmc2 Droplet V1": "p2-droplet",
                        "pbmc1 Full length": "p1-full",
                    },
                    "extra_obs": {"method": "Method", "count_source": "CountSource"},
                }
            ],
        }
    )


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    directory = tmp_path / "data" / "raw" / NAME
    umi, read = _write_sources(directory)
    return directory, umi, read


def test_umi_counts_where_they_exist_and_read_counts_otherwise(
    sources: tuple[Path, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    directory, umi, read = sources
    config = _config(tmp_path, directory)
    assert build(config, [NAME], tmp_path / "docs") == [NAME]
    adata = ad.read_h5ad(config.processed_path(NAME))
    validate_adata(adata)
    record = read_manifest(config.manifest_path).datasets[NAME]
    assert record.n_cells_source == len(READ_CELLS) == 32
    assert record.n_cells_dropped_unlabelled == 6
    assert adata.n_obs == 26
    assert list(adata.var_names) == [gene.split("_")[0] for gene in GENES]
    assert adata.var["gene_symbol"].tolist() == ["SYM0", "SYM1", "SYM2", "SYM3", ""]
    assert adata.obs.groupby("batch", observed=True)["count_source"].unique().map(
        list
    ).to_dict() == {
        "p1-droplet": ["umi"],
        "p1-full": ["read"],
        "p2-droplet": ["umi"],
    }
    assert set(adata.obs["donor"]) == {"pbmc1", "pbmc2"}
    counts = pd.DataFrame(
        adata.layers["counts"].toarray(), index=adata.obs_names, columns=adata.var_names
    )
    for cell in adata.obs_names:
        expected = (
            read[:, READ_CELLS.index(cell)] if cell in READ_ONLY else umi[:, UMI_CELLS.index(cell)]
        )
        assert counts.loc[cell].tolist() == expected.tolist()
    assert all(group.action == "kept_integer" for group in record.count_groups)


def _break_label_cell(directory: Path) -> None:
    path = directory / FILES["labels"]
    path.write_text(path.read_text().replace("pbmc1_UMI_5\t", "pbmc1_UMI_555\t"))


def _break_gene_lists(directory: Path) -> None:
    (directory / FILES["read_genes"]).write_text("\n".join(reversed(GENES)) + "\n")


def _break_metadata_order(directory: Path) -> None:
    path = directory / FILES["count_metadata"]
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n")


def _break_map(directory: Path) -> None:
    path = directory / FILES["name_map"]
    path.write_text(path.read_text().replace("old_pbmc1_UMI_1\n", "old_pbmc1_UMI_0\n"))


def _break_cell_count(directory: Path) -> None:
    path = directory / FILES["umi_cells"]
    path.write_text("\n".join(UMI_CELLS[:-1]) + "\n")


def _break_method_split(directory: Path) -> None:
    """Move one cell of a UMI library out of the UMI matrix."""
    kept = UMI_CELLS[:-1]
    (directory / FILES["umi_cells"]).write_text("\n".join(kept) + "\n")
    _write_mtx(directory / FILES["umi_matrix"], np.ones((len(GENES), len(kept)), dtype=int))


@pytest.mark.parametrize(
    ("breaker", "message"),
    [
        (_break_label_cell, "labelled cells have no count column"),
        (_break_gene_lists, "expected the same gene list"),
        (_break_metadata_order, "in the same order"),
        (_break_map, "expected unique count-matrix names"),
        (_break_cell_count, "both inside and outside the UMI matrix"),
        (_break_method_split, "both inside and outside the UMI matrix"),
    ],
)
def test_inconsistent_files_are_refused(
    sources: tuple[Path, np.ndarray, np.ndarray], tmp_path: Path, breaker: Any, message: str
) -> None:
    directory, _, _ = sources
    breaker(directory)
    config = _config(tmp_path, directory)  # hashes of the files as they now are
    with pytest.raises(SourceFormatError, match=message):
        build(config, [NAME], tmp_path / "docs")
    assert not config.processed_path(NAME).exists()


def test_matrix_shape_must_match_the_name_files(
    sources: tuple[Path, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    directory, umi, _ = sources
    _write_mtx(directory / FILES["umi_matrix"], umi[:, :-1])
    with pytest.raises(SourceFormatError, match=r"expected shape \(genes, cells\) = \(5, 24\)"):
        build(_config(tmp_path, directory), [NAME], tmp_path / "docs")


def test_missing_manual_files_are_listed_and_never_fetched(
    sources: tuple[Path, np.ndarray, np.ndarray], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, _, _ = sources
    config = _config(tmp_path, directory)

    def fail(_url: str, _dest: Path) -> None:
        raise AssertionError("a manual file must not be downloaded")

    monkeypatch.setattr(download, "_fetch", fail)
    (directory / FILES["labels"]).unlink()
    (directory / FILES["readme"]).rename(directory / "README (1).docx")
    with pytest.raises(DownloadError) as error:
        build(config, [NAME], tmp_path / "docs")
    text = str(error.value)
    assert "2 manually downloaded file(s) are missing" in text
    assert "meta.txt" in text
    assert "README.docx" in text
    assert "https://example.invalid/study" in text
    assert "counts.umi.txt.gz" not in text


def test_a_changed_manual_file_is_refused(
    sources: tuple[Path, np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    directory, _, _ = sources
    config = _config(tmp_path, directory)
    path = directory / FILES["readme"]
    path.write_bytes(b"NOT parsed")  # same size, other bytes
    with pytest.raises(DownloadError, match="expected sha256"):
        build(config, [NAME], tmp_path / "docs")
    path.write_bytes(b"not parsed, longer")
    with pytest.raises(DownloadError, match="expected 10 bytes, found 18"):
        build(config, [NAME], tmp_path / "docs")


def test_v1_build_hashes_are_unchanged_by_the_manual_field() -> None:
    """The committed manifest holds the v1.0 build hashes; the config must still give them."""
    config = load_data_config(REPO_ROOT / "configs" / "data.yaml")
    recorded = json.loads((REPO_ROOT / "data" / "manifest.json").read_text())["datasets"]
    for name in ("d1-pancreas", "d2-immune", "d3-ms"):
        assert config.build_sha256(name) == recorded[name]["build_sha256"]
    d4 = config.dataset("d4-pbmc")
    assert all(source.manual for source in d4.sources)
    assert not any(
        s.manual
        for name in ("d1-pancreas", "d2-immune", "d3-ms")
        for s in config.dataset(name).sources
    )
