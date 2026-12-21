"""UCE embeddings, from the authors' own functions. Runs in envs/uce only.

  python -m scfm_bench.models.uce.embed --model configs/models/uce_knn.yaml --input <npz>

The gene lookup, the gene sampling and the network are the official repository's code at
the pinned commit (`adata_path_to_prot_chrom_starts`, `sample_cell_sentences`,
`TransformerModel`). What differs from `eval_single_anndata.py` (docs/DECISIONS.md,
2026-12-21), each point tested in tests/test_uce_env.py:

- The global NumPy generator is seeded per cell, from the sampling seed and the barcode,
  just before the official sampling function is called. The script never seeds it.
- The script's gene and cell filters are not applied (every cell needs a prediction).
- A batch holds cells of one sequence length. The official code passes its padding mask as
  a float tensor, which PyTorch adds to the attention scores (+1 on padding) instead of
  masking, so an official embedding depends (slightly) on the longest cell in its batch.
  With no padding nothing can leak: the result is the official one at batch size 1.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing
import os
import pickle
import sys
from collections.abc import Iterator, Sequence
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from scfm_bench.config import read_yaml_mapping
from scfm_bench.models.frozen.driver import fill_and_seal
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.geneformer.genes import file_sha256
from scfm_bench.models.scgpt.tokens import cell_seed
from scfm_bench.models.uce.settings import UceCheckpoint, UceEmbedSettings, uce_key

logger = logging.getLogger(__name__)

SPECIES = "human"
# Architecture constants of evaluate.py (`run_eval`) and eval_single_anndata.py.
TOKEN_DIM, EMB_DIM, N_HEADS, HIDDEN_DIM, DROPOUT = 5120, 1280, 20, 5120, 0.05
N_TOKENS = 145469
CHROM_TOKEN_OFFSET, PAD_IDX, CHROM_RIGHT_IDX, CLS_IDX = 143574, 0, 2, 3


@contextlib.contextmanager
def _inside(directory: Path) -> Iterator[None]:
    """The official modules import each other by bare name and read a relative path."""
    before = Path.cwd()
    sys.path.insert(0, str(directory))
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(before)
        sys.path.remove(str(directory))


def official_modules(ckpt: UceCheckpoint) -> SimpleNamespace:
    """The repository's `model`, `eval_data` and `data_proc.data_utils`, hash-checked."""
    for name, expected in ckpt.code_sha256.items():
        found = file_sha256(ckpt.repo_dir / name)
        if found != expected:
            raise ValueError(f"UCE code file {name} has SHA-256 {found}, expected {expected}")
    with _inside(ckpt.repo_dir.resolve()):
        import eval_data
        import model
        from data_proc import data_utils
    return SimpleNamespace(eval_data=eval_data, model=model, data_utils=data_utils)


class GeneTables:
    """The dataset genes UCE can use, with their token, chromosome code and start."""

    def __init__(self, ckpt: UceCheckpoint, official: SimpleNamespace, symbols: Sequence[str]):
        proteins = torch.load(ckpt.model_dir / ckpt.protein_embeddings, map_location="cpu")
        known = [str(k).upper() for k in proteins]
        usable = set(known)
        self.columns = np.asarray([j for j, s in enumerate(symbols) if s.upper() in usable])
        if not self.columns.size:
            raise ValueError("no gene of this dataset has a UCE protein embedding")
        with (ckpt.model_dir / ckpt.species_offsets).open("rb") as handle:
            offset = pickle.load(handle)[SPECIES]
        positions = official.data_utils.get_spec_chrom_csv(ckpt.model_dir / ckpt.gene_positions)
        names = SimpleNamespace(var_names=[symbols[j] for j in self.columns])
        tokens, chroms, starts = official.data_utils.adata_path_to_prot_chrom_starts(
            names, SPECIES, known, positions, offset
        )
        self.tokens = tokens
        self.chroms = np.asarray(chroms)
        self.starts = np.asarray(starts)


_WORK: dict[str, Any] = {}


def _sentence(row: int) -> tuple[npt.NDArray[np.int32], int]:
    """The official token sequence of one cell, and its length."""
    w = _WORK
    counts = torch.from_numpy(w["counts"][row].toarray().astype(np.int64))
    if int(counts.sum()) == 0:
        raise ValueError(f"cell {w['barcodes'][row]} has no count in a gene UCE knows")
    weights = torch.log1p(counts)
    weights = weights / torch.sum(weights)
    np.random.seed(cell_seed(w["seed"], w["barcodes"][row]))
    sentence, _, length, _ = w["official"].eval_data.sample_cell_sentences(
        counts, weights, "cells", w["args"], {"cells": w["genes"].tokens},
        {"cells": w["genes"].chroms}, {"cells": w["genes"].starts},
    )  # fmt: skip
    return sentence[0].numpy().astype(np.int32), int(length)


class UceEmbedder:
    """Tokens on the CPU (several processes), then the network on the GPU."""

    def __init__(self, ckpt: UceCheckpoint, settings: UceEmbedSettings, workers: int = 8) -> None:
        found = {name: metadata.version(name) for name in settings.versions}
        if found != settings.versions:
            raise ValueError(f"environment has {found}, the config expects {settings.versions}")
        self.ckpt, self.settings, self.workers = ckpt, settings, workers
        self.official = official_modules(ckpt)
        for name in (ckpt.protein_embeddings, ckpt.gene_positions, ckpt.species_offsets):
            self._check(name)
        self._genes: tuple[list[str], GeneTables] | None = None
        self._model: Any = None

    def _check(self, name: str) -> None:
        found = file_sha256(self.ckpt.model_dir / name)
        if found != self.ckpt.sha256[name]:
            raise ValueError(f"{name} has SHA-256 {found}, expected {self.ckpt.sha256[name]}")

    def key(self, cells: EmbedInput) -> tuple[str, dict[str, Any]]:
        return uce_key(self.ckpt, self.settings, cells)

    def genes(self, symbols: list[str]) -> GeneTables:
        if self._genes is None or self._genes[0] != symbols:
            self._genes = (symbols, GeneTables(self.ckpt, self.official, symbols))
        return self._genes[1]

    def sentences(self, cells: EmbedInput) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
        """Token sequences (cells x pad length) and their lengths."""
        genes = self.genes(cells.symbols)
        s = self.settings
        args = SimpleNamespace(
            sample_size=s.sample_size, pad_length=s.pad_length, pad_token_idx=PAD_IDX,
            chrom_token_right_idx=CHROM_RIGHT_IDX, cls_token_idx=CLS_IDX,
            CHROM_TOKEN_OFFSET=CHROM_TOKEN_OFFSET,
        )  # fmt: skip
        _WORK.update(
            counts=cells.counts[:, genes.columns].tocsr(), barcodes=cells.barcodes, genes=genes,
            seed=s.sampling_seed, args=args, official=self.official,
        )  # fmt: skip
        rows = range(len(cells.barcodes))
        if self.workers > 1 and len(rows) > 64:
            # Forked children only run numpy and CPU tensors; they never touch CUDA.
            with multiprocessing.get_context("fork").Pool(self.workers, _one_thread) as pool:
                out = pool.map(_sentence, rows, chunksize=32)
        else:
            out = [_sentence(i) for i in rows]
        return np.stack([t for t, _ in out]), np.asarray([n for _, n in out], dtype=np.int64)

    def model(self) -> Any:
        """The pretrained network on the GPU, every weight loaded (strict), eval mode."""
        if self._model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("UCE embedding needs a CUDA GPU")
            self._check(self.ckpt.weights)
            net = self.official.model.TransformerModel(
                token_dim=TOKEN_DIM, d_model=EMB_DIM, nhead=N_HEADS, d_hid=HIDDEN_DIM,
                nlayers=self.ckpt.n_layers, dropout=DROPOUT, output_dim=EMB_DIM,
            )  # fmt: skip
            # The token table is part of the checkpoint (evaluate.py loads it the same way).
            table = torch.zeros(N_TOKENS, TOKEN_DIM)
            # Called through an `Any` name: torch leaves `from_pretrained` untyped, and a
            # `type: ignore` for that is itself an error where torch is not installed (CI).
            from_pretrained: Any = torch.nn.Embedding.from_pretrained
            net.pe_embedding = from_pretrained(table)
            state = torch.load(self.ckpt.model_dir / self.ckpt.weights, map_location="cpu")
            net.load_state_dict(state, strict=True)
            self._model = net.eval().to("cuda")
        return self._model

    def forward(self, tokens: npt.NDArray[np.int32], length: int) -> npt.NDArray[np.float32]:
        """Embeddings of cells that all have `length` tokens (full precision, no padding)."""
        net = self.model()
        batch = torch.from_numpy(tokens[:, :length].astype(np.int64)).to("cuda")
        with torch.no_grad():
            x = net.pe_embedding(batch.permute(1, 0))
            x = torch.nn.functional.normalize(x, dim=2)
            _, embedding = net.forward(x, mask=torch.ones(batch.shape, device="cuda"))
        return np.asarray(embedding.cpu().numpy(), dtype=np.float32)

    def embed(self, cells: EmbedInput) -> npt.NDArray[np.float32]:
        tokens, lengths = self.sentences(cells)
        out = np.zeros((len(lengths), EMB_DIM), dtype=np.float32)
        for length in np.unique(lengths)[::-1]:
            rows = np.flatnonzero(lengths == length)
            for first in range(0, len(rows), self.settings.batch_size):
                idx = rows[first : first + self.settings.batch_size]
                out[idx] = self.forward(tokens[idx], int(length))
        return out


def _one_thread() -> None:
    torch.set_num_threads(1)


def from_config(path: Path, batch_size: int | None = None) -> UceEmbedder:
    params = read_yaml_mapping(path)["params"]
    settings = UceEmbedSettings.model_validate(params["embedding"])
    if batch_size is not None:
        settings = settings.model_copy(update={"batch_size": batch_size})
    return UceEmbedder(UceCheckpoint.model_validate(params["checkpoint"]), settings)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fill the UCE embedding cache.")
    parser.add_argument("--model", type=Path, default=Path("configs/models/uce_knn.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="instead of the config's cache")
    args = parser.parse_args(argv)
    embedder = from_config(args.model)
    cache_dir = args.cache_dir or embedder.settings.cache_dir
    cells = EmbedInput.load(args.input)
    print(json.dumps(fill_and_seal(embedder, cells, cache_dir, "uce"), indent=2))


if __name__ == "__main__":
    main()
