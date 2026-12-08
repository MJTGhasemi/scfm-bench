"""Map a dataset's genes to Geneformer tokens, as Geneformer's tokenizer does. Pure.

Geneformer's `TranscriptomeTokenizer` (geneformer/tokenizer.py, `sum_ensembl_ids` and
`tokenize_anndata`, at the revision pinned in docs/DECISIONS.md, Stage 6) does this:

1. Each gene's Ensembl ID, upper-cased, is looked up in the gene mapping dictionary
   (restricted to entries whose target is in the token dictionary). Genes without an entry
   are dropped.
2. If several genes map to the same target, their counts are summed per cell. The summed
   genes then come after all other genes, in order of first appearance; otherwise the
   genes keep the dataset's order.
3. Only targets in the token dictionary are tokenized (the "protein-coding and miRNA" list,
   which is the token dictionary's keys).

The column order matters: ranks are computed with `np.argsort`, which is not stable, so
equal values are ordered by their position. Keeping the official order keeps the official
tokens, ties included. A test in the Geneformer environment compares the two.
"""

from __future__ import annotations

import hashlib
import pickle
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from anndata import AnnData
from scipy import sparse

from scfm_bench.data.schema import COUNTS_LAYER

ENSEMBL_COL = "ensembl_id"
SPECIAL_TOKENS = ("<pad>", "<mask>", "<cls>", "<eos>")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_checked(path: Path, expected_sha256: str) -> dict[str, object]:
    found = file_sha256(path)
    if found != expected_sha256:
        raise ValueError(f"{path} has SHA-256 {found}, expected {expected_sha256}")
    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a pickled dict, found {type(loaded).__name__}")
    return loaded


@dataclass(frozen=True)
class GeneDictionaries:
    """Geneformer's token dictionary, nonzero-median dictionary and gene mapping dictionary.

    `mapping` is already restricted to targets in `token_ids`, as the tokenizer does.
    """

    token_ids: dict[str, int]
    medians: dict[str, float]
    mapping: dict[str, str]

    @classmethod
    def load(cls, paths: Mapping[str, Path], sha256: Mapping[str, str]) -> GeneDictionaries:
        """Load the three dictionaries from `paths` (keys token, median, mapping).

        Raises:
            ValueError: on a hash mismatch, a missing special token, or a vocabulary gene
                without a median.
        """
        tokens = _load_checked(paths["token"], sha256["token"])
        medians = _load_checked(paths["median"], sha256["median"])
        mapping = _load_checked(paths["mapping"], sha256["mapping"])
        token_ids = {str(k): int(v) for k, v in tokens.items()}  # type: ignore[call-overload]
        missing = [t for t in SPECIAL_TOKENS if t not in token_ids]
        if missing:
            raise ValueError(f"token dictionary lacks {missing}")
        genes = [g for g in token_ids if g not in SPECIAL_TOKENS]
        no_median = [g for g in genes if g not in medians]
        if no_median:
            raise ValueError(
                f"{len(no_median)} vocabulary genes have no median, e.g. {no_median[:3]}"
            )
        return cls(
            token_ids=token_ids,
            medians={g: float(medians[g]) for g in genes},  # type: ignore[arg-type]
            mapping={str(k): str(v) for k, v in mapping.items() if str(v) in token_ids},
        )

    def special(self, name: str) -> int:
        return self.token_ids[name]


def gene_targets(adata: AnnData, dicts: GeneDictionaries) -> list[str | None]:
    """The vocabulary gene each gene of `adata` maps to, or None (official step 1)."""
    ids = adata.var[ENSEMBL_COL].astype(str).str.upper()
    return [dicts.mapping.get(g) for g in ids]


@dataclass(frozen=True)
class TokenColumns:
    """Which dataset genes feed each tokenized column, in the official column order."""

    genes: list[str]  # vocabulary Ensembl ID of each column
    sources: list[list[int]]  # dataset gene indices summed into each column

    @property
    def n_collapsed(self) -> int:
        """Dataset genes that share a column with another gene."""
        return sum(len(s) for s in self.sources if len(s) > 1)


def token_columns(targets: Sequence[str | None], dicts: GeneDictionaries) -> TokenColumns:
    """The official column order (step 2) restricted to vocabulary genes (step 3).

    Raises:
        ValueError: if no gene maps to the vocabulary.
    """
    mapped = [(j, t) for j, t in enumerate(targets) if t is not None]
    if not mapped:
        raise ValueError("no gene of this dataset maps to the Geneformer vocabulary")
    counts = Counter(t for _, t in mapped)
    single = [(t, [j]) for j, t in mapped if counts[t] == 1]
    first: dict[str, list[int]] = {}
    for j, t in mapped:
        if counts[t] > 1:
            first.setdefault(t, []).append(j)
    columns = single + list(first.items())
    columns = [(t, s) for t, s in columns if t in dicts.medians]
    return TokenColumns(genes=[t for t, _ in columns], sources=[s for _, s in columns])


def column_counts(adata: AnnData, columns: TokenColumns) -> sparse.csr_matrix:
    """Raw counts per tokenized column (genes sharing a column summed per cell)."""
    rows = [j for s in columns.sources for j in s]
    cols = [c for c, s in enumerate(columns.sources) for _ in s]
    indicator = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(adata.n_vars, len(columns.genes)),
    )
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER], dtype=np.float64)
    return sparse.csr_matrix(counts @ indicator)


def total_counts(adata: AnnData) -> npt.NDArray[np.float64]:
    """Each cell's total raw count over all its genes: the tokenizer's `n_counts`."""
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER], dtype=np.float64)
    return np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()


def coverage_report(adata: AnnData, dicts: GeneDictionaries) -> dict[str, float | int]:
    """How much of `adata` reaches Geneformer's input, over genes and over raw counts."""
    targets = gene_targets(adata, dicts)
    columns = token_columns(targets, dicts)
    used = np.zeros(adata.n_vars, dtype=bool)
    for s in columns.sources:
        used[s] = True
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER])
    per_gene = np.asarray(counts.sum(axis=0)).ravel()
    total = float(per_gene.sum())
    has_id = adata.var[ENSEMBL_COL].astype(str).str.len().to_numpy() > 0
    return {
        "n_genes": int(adata.n_vars),
        "n_with_ensembl_id": int(has_id.sum()),
        "n_in_vocabulary": int(used.sum()),
        "share_genes_in_vocabulary": float(used.mean()),
        "share_counts_in_vocabulary": float(per_gene[used].sum() / total) if total else 0.0,
        "n_tokens": len(columns.genes),
        "n_genes_sharing_a_token": columns.n_collapsed,
        "share_vocabulary_covered": len(columns.genes) / len(dicts.medians),
    }
