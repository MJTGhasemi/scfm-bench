"""Map between gene symbols and Ensembl gene IDs with one Ensembl GTF annotation."""

from __future__ import annotations

import gzip
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from scfm_bench.data.spec import NativeGeneId

UNMAPPED = ""
_GENE_ID = re.compile(r'gene_id "([^"]+)"')
_GENE_NAME = re.compile(r'gene_name "([^"]+)"')
_ENSEMBL_VERSION = re.compile(r"\.\d+$")


class GeneAnnotationError(ValueError):
    """Raised when the annotation file holds no usable gene records."""


@dataclass(frozen=True)
class GeneCoverage:
    """How much of a dataset has both identifiers.

    Shares of counts weight each gene by its total raw count, which is what a model
    that needs the identifier actually loses.
    """

    n_genes: int
    n_with_gene_symbol: int
    n_with_ensembl_id: int
    # Native identifiers that matched more than one record in the annotation.
    n_ambiguous: int
    share_genes_with_gene_symbol: float
    share_genes_with_ensembl_id: float
    share_counts_with_gene_symbol: float
    share_counts_with_ensembl_id: float


def read_gtf_genes(path: Path) -> pd.DataFrame:
    """Read the gene records of a gzipped Ensembl GTF.

    Returns:
        One row per gene with columns `ensembl_id` (unversioned) and `gene_symbol`
        (empty when the annotation gives the gene no name), sorted by `ensembl_id`.

    Raises:
        GeneAnnotationError: if the file has no gene records.
    """
    rows: list[tuple[str, str]] = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split("\t", 9)
            if len(fields) < 9 or fields[2] != "gene":
                continue
            gene_id = _GENE_ID.search(fields[8])
            if gene_id is None:
                continue
            name = _GENE_NAME.search(fields[8])
            rows.append((gene_id.group(1), name.group(1) if name else UNMAPPED))
    if not rows:
        raise GeneAnnotationError(f"{path}: expected GTF gene records, found none")
    table = pd.DataFrame(rows, columns=["ensembl_id", "gene_symbol"])
    return table.drop_duplicates("ensembl_id").sort_values("ensembl_id", ignore_index=True)


def map_genes(
    native_ids: Sequence[str], native: NativeGeneId, annotation: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Give every gene a `gene_symbol` and an `ensembl_id`.

    The native identifier is kept as it is (Ensembl version suffixes are removed); the
    other one is looked up by exact match and is `UNMAPPED` when there is no match.
    A symbol that names several Ensembl genes gets the smallest ID, so the result is
    deterministic.

    Returns:
        (`var` table indexed by the native IDs, number of ambiguous native IDs).
    """
    ids = [str(gene) for gene in native_ids]
    if native == "ensembl_id":
        own = [_ENSEMBL_VERSION.sub("", gene) for gene in ids]
        lookup = annotation.set_index("ensembl_id")["gene_symbol"]
        n_ambiguous = 0
        var = pd.DataFrame({"gene_symbol": lookup.reindex(own).fillna(UNMAPPED).to_numpy()})
        var["ensembl_id"] = own
    else:
        named = annotation[annotation["gene_symbol"] != UNMAPPED]
        per_symbol = named.groupby("gene_symbol")["ensembl_id"].agg(["min", "size"])
        matched = per_symbol.reindex(ids)
        n_ambiguous = int((matched["size"] > 1).sum())
        var = pd.DataFrame({"gene_symbol": ids})
        var["ensembl_id"] = matched["min"].fillna(UNMAPPED).to_numpy()
    var.index = pd.Index(ids, name="gene")
    return var[["gene_symbol", "ensembl_id"]], n_ambiguous


def gene_coverage(var: pd.DataFrame, counts: sparse.csr_matrix, n_ambiguous: int) -> GeneCoverage:
    """Summarize identifier coverage over genes and over raw counts."""
    per_gene = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
    total = float(per_gene.sum())
    has_symbol = (var["gene_symbol"] != UNMAPPED).to_numpy()
    has_ensembl = (var["ensembl_id"] != UNMAPPED).to_numpy()

    def count_share(mask: np.ndarray) -> float:
        return float(per_gene[mask].sum() / total) if total > 0 else 0.0

    return GeneCoverage(
        n_genes=len(var),
        n_with_gene_symbol=int(has_symbol.sum()),
        n_with_ensembl_id=int(has_ensembl.sum()),
        n_ambiguous=n_ambiguous,
        share_genes_with_gene_symbol=float(has_symbol.mean()),
        share_genes_with_ensembl_id=float(has_ensembl.mean()),
        share_counts_with_gene_symbol=count_share(has_symbol),
        share_counts_with_ensembl_id=count_share(has_ensembl),
    )
