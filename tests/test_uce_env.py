"""Fidelity checks that need the UCE environment (envs/uce), a GPU and exported cells.

Run with `make test-uce`. They compare the adapter with the authors' script code
(`evaluate.AnndataProcessor`) at the pinned commit, on training and validation cells.
No label is read: the exported files hold none.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("accelerate")

from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.scgpt.tokens import cell_seed
from scfm_bench.models.uce.embed import UceEmbedder, from_config

REPO = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("SCFM_EMBED_INPUTS", "/root/embed_inputs"))
# The archive's protein embeddings of all species, unpacked: the official code loads them all.
PROTEINS = Path(os.environ.get("UCE_PROTEINS", "/root/uce_pe/protein_embeddings"))
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms", "d4-pbmc")
pytestmark = [pytest.mark.uce, pytest.mark.gpu]


@pytest.fixture(scope="module")
def embedder() -> UceEmbedder:
    return from_config(REPO / "configs/models/uce_knn.yaml")


def _cells(dataset: str, n: int, seed: int) -> EmbedInput:
    cells = EmbedInput.load(INPUTS / f"{dataset}.trainval.npz")
    return cells.rows(np.random.default_rng(seed).choice(len(cells.barcodes), n, replace=False))


def _official(cells: EmbedInput, ckpt, work: Path, batch_size: int, monkeypatch) -> np.ndarray:
    """`eval_single_anndata.py`'s three steps on `cells`, with the sampling seeded per cell."""
    import anndata as ad

    (work / "model_files").mkdir(parents=True)
    shutil.copy(ckpt.repo_dir / "model_files/new_species_protein_embeddings.csv",
                work / "model_files")  # fmt: skip
    (work / "model_files/protein_embeddings").symlink_to(PROTEINS)
    monkeypatch.chdir(work)
    monkeypatch.syspath_prepend(str(ckpt.repo_dir))
    import eval_data
    import evaluate
    from accelerate import Accelerator

    adata = ad.AnnData(cells.counts.astype(np.float32))
    adata.obs_names = cells.barcodes
    adata.var_names = cells.symbols
    adata.write_h5ad(work / "cells.h5ad")
    original = eval_data.MultiDatasetSentences.__getitem__

    def seeded(self, idx):
        np.random.seed(cell_seed(0, cells.barcodes[idx]))
        return original(self, idx)

    monkeypatch.setattr(eval_data.MultiDatasetSentences, "__getitem__", seeded)
    args = SimpleNamespace(
        adata_path=str(work / "cells.h5ad"), dir=f"{work}/", species="human", filter=False,
        skip=True, model_loc=str(ckpt.model_dir / ckpt.weights), batch_size=batch_size,
        pad_length=1536, pad_token_idx=0, chrom_token_left_idx=1, chrom_token_right_idx=2,
        cls_token_idx=3, CHROM_TOKEN_OFFSET=143574, sample_size=1024, CXG=True,
        nlayers=ckpt.n_layers, output_dim=1280, d_hid=5120, token_dim=5120, multi_gpu=False,
        spec_chrom_csv_path=str(ckpt.model_dir / ckpt.gene_positions),
        token_file=str(ckpt.model_dir / "all_tokens.torch"),
        protein_embeddings_dir=str(work / "model_files/protein_embeddings"),
        offset_pkl_path=str(ckpt.model_dir / ckpt.species_offsets),
    )  # fmt: skip
    processor = evaluate.AnndataProcessor(args, Accelerator(project_dir=args.dir))
    processor.preprocess_anndata()
    processor.generate_idxs()
    processor.run_evaluation()
    out = ad.read_h5ad(work / "cells_uce_adata.h5ad")
    assert out.obs_names.tolist() == cells.barcodes
    return np.asarray(out.obsm["X_uce"])


@pytest.mark.parametrize("dataset", ["d1-pancreas", "d3-ms"])
def test_embeddings_equal_the_official_script(embedder, dataset, tmp_path, monkeypatch) -> None:
    cells = _cells(dataset, 16, seed=1)
    ours = embedder.embed(cells)
    embedder._model = None  # the official code loads its own copy
    official = _official(cells, embedder.ckpt, tmp_path / "work", 1, monkeypatch)
    print(f"{dataset}: max abs difference from the official script {np.abs(ours - official).max()}")
    np.testing.assert_allclose(ours, official, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(ours, axis=1), 1, atol=1e-5)


def test_official_batches_leak_padding(embedder, tmp_path, monkeypatch) -> None:
    """Why the adapter batches equal lengths: the official result moves with its batch."""
    cells = _cells("d1-pancreas", 16, seed=1)
    alone = embedder.embed(cells)
    embedder._model = None
    batched = _official(cells, embedder.ckpt, tmp_path / "work", 16, monkeypatch)
    cosine = (alone * batched).sum(axis=1)
    print(f"official batch 16 against batch 1: max abs {np.abs(alone - batched).max()}, "
          f"min cosine {cosine.min()}")  # fmt: skip
    # Small, but well above the 1e-6 agreement at batch size 1 (the test above).
    assert np.abs(alone - batched).max() > 1e-5


@pytest.mark.parametrize("dataset", DATASETS)
def test_embeddings_do_not_depend_on_batch_or_file(embedder, dataset) -> None:
    cells = _cells(dataset, 60, seed=2)
    full = embedder.embed(cells)
    order = list(range(59, -1, -2))  # half the cells, reversed: another file, other batches
    part = embedder.embed(cells.rows(order))
    print(f"{dataset}: max abs difference between files {np.abs(part - full[order]).max()}")
    np.testing.assert_allclose(part, full[order], atol=1e-5)
    genes = embedder.genes(cells.symbols)
    share = cells.counts[:, genes.columns].sum() / cells.counts.sum()
    print(f"{dataset}: {len(genes.columns)} of {len(cells.symbols)} genes, {share:.4f} of counts")
    assert share > 0.5


def test_code_hash_mismatch_is_refused(embedder) -> None:
    from scfm_bench.models.uce.embed import official_modules

    bad = embedder.ckpt.model_copy(update={"code_sha256": {"model.py": "0" * 64}})
    with pytest.raises(ValueError, match="SHA-256"):
        official_modules(bad)
    assert "eval_data" in sys.modules
