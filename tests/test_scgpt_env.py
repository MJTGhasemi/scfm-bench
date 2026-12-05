"""Checks that need the scGPT environment (envs/scgpt); the `gpu` ones also need CUDA.

Run with `make test-scgpt`. They compare this adapter with scGPT's own functions, so a
silent difference from the authors' preprocessing fails here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("scgpt")

from scfm_bench.config import read_yaml_mapping
from scfm_bench.models.scgpt.tokens import TokenSettings, tokenize_cell, tokenize_cells

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.scgpt


def _row(rng: np.random.Generator, n_genes: int, n_expressed: int) -> np.ndarray:
    row = np.zeros(n_genes, dtype=np.float32)
    idx = rng.choice(n_genes, n_expressed, replace=False)
    row[idx] = rng.integers(1, 20, n_expressed)  # many ties, as in real counts
    return row


def test_fine_tune_tokens_equal_scgpt_binning_and_tokenizer() -> None:
    import torch
    from scgpt.preprocess import binning
    from scgpt.tokenizer import tokenize_batch

    rng = np.random.default_rng(0)
    gene_ids = np.arange(100, 400, dtype=np.int64)
    row = _row(rng, len(gene_ids), 120)
    settings = TokenSettings(cls_id=7, cls_value=0.0, n_bins=51, max_len=301, sample=False)
    genes, values = tokenize_cell(gene_ids, row, settings, rng_seed=123)

    # The tutorial: Preprocessor bins the whole row, tokenize_batch drops zeros, adds <cls>.
    np.random.seed(123)
    binned = binning(row.copy(), 51)
    ((ref_genes, ref_values, _),) = tokenize_batch(
        binned[None, :], gene_ids, append_cls=True, include_zero_gene=False, cls_id=7
    )
    np.testing.assert_array_equal(genes, ref_genes.numpy())
    np.testing.assert_array_equal(values, ref_values.numpy())
    assert isinstance(ref_values, torch.Tensor)


def test_zero_shot_tokens_sample_after_binning() -> None:
    from scgpt.preprocess import binning

    rng = np.random.default_rng(1)
    gene_ids = np.arange(5000, dtype=np.int64)
    row = _row(rng, len(gene_ids), 2000)
    settings = TokenSettings(cls_id=9, cls_value=-2.0, n_bins=51, max_len=1200, sample=True)
    genes, values = tokenize_cell(gene_ids, row, settings, rng_seed=5)
    assert len(genes) == 1200
    assert (genes[0], values[0]) == (9, -2.0)
    assert len(set(genes[1:].tolist())) == 1199
    # The values are the bins computed over all expressed genes, then sampled.
    expressed = np.flatnonzero(row)
    np.random.seed(5)
    full_bins = dict(zip(gene_ids[expressed], binning(row[expressed], 51), strict=True))
    np.testing.assert_array_equal(values[1:], [full_bins[g] for g in genes[1:]])
    with pytest.raises(ValueError, match="sampling is off"):
        tokenize_cell(gene_ids, row, settings.__class__(9, -2.0, 51, 1200, False), 5)


def test_tokens_of_a_cell_do_not_depend_on_its_neighbours() -> None:
    rng = np.random.default_rng(2)
    gene_ids = np.arange(300, dtype=np.int64)
    rows = sparse.csr_matrix(np.stack([_row(rng, 300, 80) for _ in range(3)]))
    settings = TokenSettings(cls_id=1, cls_value=0.0, n_bins=51, max_len=301, sample=False)
    together = tokenize_cells(rows, gene_ids, ["a", "b", "c"], settings, seed=0)
    alone = tokenize_cells(rows[[2]], gene_ids, ["c"], settings, seed=0)
    np.testing.assert_array_equal(together[2][1], alone[0][1])


def _checkpoint_params() -> dict[str, object]:
    params = read_yaml_mapping(REPO_ROOT / "configs" / "models" / "scgpt_finetune.yaml")["params"]
    return dict(params["checkpoint"])


@pytest.mark.gpu
@pytest.mark.parametrize("do_mvc", [False, True])
def test_every_pretrained_weight_loads(do_mvc: bool) -> None:
    from scfm_bench.models.scgpt.backbone import build_model, load_checkpoint

    params = _checkpoint_params()
    ckpt = load_checkpoint(Path(str(params["checkpoint_dir"])), dict(params["checkpoint_sha256"]))
    # build_model raises if anything outside the classifier head stays at initialisation.
    model = build_model(
        ckpt,
        n_cls=5,
        dropout=0.2,
        do_mvc=do_mvc,
        use_flash_attn=True,
        trainable_prefixes=("cls_decoder.",),
    )
    assert sum(p.numel() for p in model.parameters()) > 40_000_000


@pytest.mark.gpu
def test_frozen_embeddings_are_unit_norm_and_order_independent() -> None:
    from scfm_bench.models.scgpt.backbone import build_model, cuda_device, embed, load_checkpoint

    params = _checkpoint_params()
    ckpt = load_checkpoint(Path(str(params["checkpoint_dir"])), dict(params["checkpoint_sha256"]))
    model = build_model(
        ckpt,
        n_cls=1,
        dropout=0.2,
        do_mvc=True,
        use_flash_attn=True,
        trainable_prefixes=("cls_decoder.",),
    ).to(cuda_device())
    rng = np.random.default_rng(3)
    gene_ids = np.arange(1000, 1400, dtype=np.int64)
    rows = sparse.csr_matrix(np.stack([_row(rng, 400, 150) for _ in range(4)]))
    settings = TokenSettings(ckpt.cls_id, ckpt.pad_value, 51, 1200, True)
    tokens = tokenize_cells(rows, gene_ids, ["a", "b", "c", "d"], settings, seed=0)
    batch = embed(model, ckpt, tokens, 64, cuda_device())
    single = embed(model, ckpt, tokens[3:], 64, cuda_device())
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)
    # fp16 autocast: matrix kernels can differ with the batch shape, so allow rounding.
    np.testing.assert_allclose(batch[3], single[0], atol=5e-3)
