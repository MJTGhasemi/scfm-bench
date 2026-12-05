"""Turn one cell's counts into scGPT input tokens, as scGPT's own code does.

Two official paths are mirrored (scGPT commit cebd6fa):
  - zero-shot embedding (`tasks/cell_emb.py`, `DataCollator`): every expressed gene in the
    vocabulary, binned, then randomly sampled down to `max_len - 1` genes in random order
    when there are more; the <cls> token carries `pad_value`.
  - annotation fine-tuning (`Tutorial_Annotation`, `tokenize_and_pad_batch`): the expressed
    genes among the selected ones, binned, in gene order; the <cls> token carries 0.
Binning is scGPT's `preprocess.binning` (per-cell quantiles of the non-zero values; ties
spread with the global numpy RNG). Each cell gets its own RNG seed derived from the run
seed and its barcode, so a cell's tokens do not depend on which other cells are processed
with it or in what order. scGPT draws one stream for all cells instead; the distribution
of the draws is the same.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

IntArray = npt.NDArray[np.int64]
Float32Array = npt.NDArray[np.float32]


def cell_seed(seed: int, barcode: str) -> int:
    """A 32-bit RNG seed for one cell, fixed by the run seed and the barcode."""
    digest = hashlib.sha256(f"{seed}:{barcode}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


@dataclass(frozen=True)
class TokenSettings:
    """How a cell becomes tokens. `max_len` counts the <cls> token."""

    cls_id: int
    cls_value: float
    n_bins: int
    max_len: int
    # True for the zero-shot path: sample genes when a cell expresses too many.
    sample: bool


def bin_values(values: Float32Array, n_bins: int, rng_seed: int) -> Float32Array:
    """scGPT's per-cell binning of the non-zero `values`, with its tie RNG seeded."""
    if values.size == 0:
        return values.astype(np.float32)
    from scgpt.preprocess import binning

    np.random.seed(rng_seed)  # scgpt's _digitize breaks ties with np.random.rand
    return np.asarray(binning(values.astype(np.float32), n_bins), dtype=np.float32)


def tokenize_cell(
    gene_ids: IntArray, row: Float32Array, settings: TokenSettings, rng_seed: int
) -> tuple[IntArray, Float32Array]:
    """Gene ids and binned values of one cell, <cls> first.

    Raises:
        ValueError: if a cell expresses more genes than `max_len - 1` and sampling is off.
    """
    expressed = np.flatnonzero(row)
    genes = gene_ids[expressed]
    values = bin_values(row[expressed], settings.n_bins, rng_seed)
    if genes.size > settings.max_len - 1:
        if not settings.sample:
            raise ValueError(
                f"a cell expresses {genes.size} genes, above max_len - 1 = "
                f"{settings.max_len - 1}, and sampling is off"
            )
        keep = np.random.default_rng(rng_seed).permutation(genes.size)[: settings.max_len - 1]
        genes, values = genes[keep], values[keep]
    genes = np.concatenate([[settings.cls_id], genes]).astype(np.int64)
    values = np.concatenate([[settings.cls_value], values]).astype(np.float32)
    return genes, values


def tokenize_cells(
    counts: sparse.csr_matrix,
    gene_ids: IntArray,
    barcodes: Sequence[str],
    settings: TokenSettings,
    seed: int,
) -> list[tuple[IntArray, Float32Array]]:
    """`tokenize_cell` for every row of `counts` (cells by the genes of `gene_ids`)."""
    if counts.shape != (len(barcodes), len(gene_ids)):
        raise ValueError(
            f"counts have shape {counts.shape}, expected {(len(barcodes), len(gene_ids))}"
        )
    csr = sparse.csr_matrix(counts, dtype=np.float32)
    out = []
    for i, barcode in enumerate(barcodes):
        row = np.asarray(csr[i].toarray()).ravel()
        out.append(tokenize_cell(gene_ids, row, settings, cell_seed(seed, barcode)))
    return out


def pad_tokens(
    cells: Sequence[tuple[IntArray, Float32Array]], pad_id: int, pad_value: float
) -> tuple[IntArray, Float32Array]:
    """Stack cells into (n, longest) arrays, padding with `pad_id` and `pad_value`."""
    width = max(len(g) for g, _ in cells)
    genes = np.full((len(cells), width), pad_id, dtype=np.int64)
    values = np.full((len(cells), width), pad_value, dtype=np.float32)
    for i, (g, v) in enumerate(cells):
        genes[i, : len(g)] = g
        values[i, : len(v)] = v
    return genes, values
