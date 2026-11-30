import gzip
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from scfm_bench.data.genes import (
    UNMAPPED,
    GeneAnnotationError,
    gene_coverage,
    map_genes,
    read_gtf_genes,
)

GTF_LINES = [
    "#!genome-build GRCh38",
    '1\tsrc\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG002"; gene_version "1"; gene_name "AAA";',
    '1\tsrc\ttranscript\t1\t9\t.\t+\t.\tgene_id "ENSG002"; transcript_id "ENST1";',
    '1\tsrc\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG001"; gene_name "DUP";',
    '1\tsrc\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG003"; gene_name "DUP";',
    '1\tsrc\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG004"; gene_biotype "lncRNA";',
]


@pytest.fixture
def gtf(tmp_path: Path) -> Path:
    path = tmp_path / "genes.gtf.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(GTF_LINES) + "\n")
    return path


def test_read_gtf_keeps_only_gene_records(gtf: Path) -> None:
    table = read_gtf_genes(gtf)
    assert table["ensembl_id"].tolist() == ["ENSG001", "ENSG002", "ENSG003", "ENSG004"]
    assert table["gene_symbol"].tolist() == ["DUP", "AAA", "DUP", UNMAPPED]


def test_read_gtf_without_genes_fails(tmp_path: Path) -> None:
    path = tmp_path / "empty.gtf.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("#!only a header\n")
    with pytest.raises(GeneAnnotationError, match="found none"):
        read_gtf_genes(path)


def test_symbols_map_to_ensembl_ids(gtf: Path) -> None:
    var, n_ambiguous = map_genes(["AAA", "DUP", "NOPE"], "gene_symbol", read_gtf_genes(gtf))
    assert var.index.tolist() == ["AAA", "DUP", "NOPE"]
    assert var["gene_symbol"].tolist() == ["AAA", "DUP", "NOPE"]
    # DUP names two genes: the smallest ID wins and the symbol is counted as ambiguous.
    assert var["ensembl_id"].tolist() == ["ENSG002", "ENSG001", UNMAPPED]
    assert n_ambiguous == 1


def test_ensembl_ids_map_to_symbols_and_lose_versions(gtf: Path) -> None:
    var, n_ambiguous = map_genes(
        ["ENSG002.7", "ENSG004", "ENSG999"], "ensembl_id", read_gtf_genes(gtf)
    )
    assert var["ensembl_id"].tolist() == ["ENSG002", "ENSG004", "ENSG999"]
    assert var["gene_symbol"].tolist() == ["AAA", UNMAPPED, UNMAPPED]
    assert n_ambiguous == 0


def test_coverage_is_weighted_by_counts(gtf: Path) -> None:
    var, n_ambiguous = map_genes(["AAA", "DUP", "NOPE"], "gene_symbol", read_gtf_genes(gtf))
    # Gene totals 6, 3, 1: two of three genes mapped, carrying 9 of 10 counts.
    counts = sparse.csr_matrix(np.array([[4, 3, 0], [2, 0, 1]]))
    coverage = gene_coverage(var, counts, n_ambiguous)
    assert coverage.n_genes == 3
    assert coverage.n_with_ensembl_id == 2
    assert coverage.n_with_gene_symbol == 3
    assert coverage.share_genes_with_ensembl_id == pytest.approx(2 / 3)
    assert coverage.share_counts_with_ensembl_id == pytest.approx(0.9)
    assert coverage.share_counts_with_gene_symbol == pytest.approx(1.0)
