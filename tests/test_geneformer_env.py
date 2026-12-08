"""Checks that need the Geneformer environment (envs/geneformer); `gpu` ones also need CUDA.

Run with `make test-geneformer`. They compare this adapter with Geneformer's own
`TranscriptomeTokenizer` and `EmbExtractor` at the pinned revision, on real cells of each
dataset (no labels are used), so a silent difference from the official recipe fails here.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("geneformer")

from scfm_bench.config import H5adDatasetConfig, read_yaml_mapping
from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.models.geneformer import genes as gm
from scfm_bench.models.geneformer.models import (
    GeneformerCheckpoint,
    GeneformerEmbedder,
    GeneformerEmbedSettings,
)

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
pytestmark = pytest.mark.geneformer


def _params() -> dict:
    return read_yaml_mapping(REPO / "configs/models/geneformer_knn.yaml")["params"]


def _embedder(tmp_path: Path, batch_size: int | None = None) -> GeneformerEmbedder:
    p = _params()
    emb = {**p["embedding"], "cache_dir": tmp_path / "cache"}
    if batch_size is not None:
        emb["batch_size"] = batch_size
    return GeneformerEmbedder(
        GeneformerCheckpoint.model_validate(p["checkpoint"]),
        GeneformerEmbedSettings.model_validate(emb),
    )


def _cells(dataset: str, n: int, seed: int) -> ad.AnnData:
    cfg = H5adDatasetConfig.model_validate(
        read_yaml_mapping(REPO / f"configs/runs/{dataset}.dataset.yaml")
    )
    full = ad.read_h5ad(REPO / cfg.path)
    rows = np.sort(np.random.default_rng(seed).choice(full.n_obs, n, replace=False))
    return full[rows].copy()


def _official_input(adata: ad.AnnData, path: Path) -> None:
    """The tokenizer's input: raw counts in X, `ensembl_id`, `n_counts`, a barcode column."""
    counts = sparse.csr_matrix(adata.layers[COUNTS_LAYER])
    out = ad.AnnData(X=counts, obs=adata.obs[[]].copy(), var=adata.var[[gm.ENSEMBL_COL]].copy())
    out.obs["n_counts"] = np.asarray(counts.sum(axis=1)).ravel()
    out.obs["barcode"] = [str(b) for b in adata.obs_names]
    out.write_h5ad(path)


def _official_tokenizer():
    from geneformer import TranscriptomeTokenizer

    d = _params()["checkpoint"]["dictionaries"]
    return TranscriptomeTokenizer(
        {"barcode": "barcode"},
        nproc=1,
        gene_median_file=d["median"],
        token_dictionary_file=d["token"],
        gene_mapping_file=d["mapping"],
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_tokens_equal_the_official_tokenizer(dataset: str, tmp_path: Path) -> None:
    adata = _cells(dataset, 400, seed=0)
    path = tmp_path / "cells.h5ad"
    _official_input(adata, path)
    tk = _official_tokenizer()
    cells, meta, counts = tk.tokenize_anndata(path)
    official = tk.create_dataset(cells, meta, counts)
    assert official["barcode"] == [str(b) for b in adata.obs_names]

    embedder = _embedder(tmp_path)
    ours = embedder.tokens(adata, embedder._columns(adata))
    assert len(ours) == len(official)
    for i, (mine, theirs) in enumerate(zip(ours, official["input_ids"], strict=True)):
        np.testing.assert_array_equal(mine, np.asarray(theirs), err_msg=f"cell {i}")
    # The test covers truncation where the data has cells that long.
    assert max(len(t) for t in ours) <= _params()["embedding"]["max_len"]


@pytest.mark.gpu
def test_embeddings_equal_the_official_extractor(tmp_path: Path) -> None:
    from geneformer import EmbExtractor

    adata = _cells("d1-pancreas", 24, seed=1)
    path = tmp_path / "cells.h5ad"
    _official_input(adata, path)
    tk = _official_tokenizer()
    cells, meta, counts = tk.tokenize_anndata(path)
    tk.create_dataset(cells, meta, counts).save_to_disk(str(tmp_path / "cells.dataset"))

    p = _params()
    extractor = EmbExtractor(
        model_type="Pretrained",
        emb_mode="cls",
        emb_layer=-1,
        max_ncells=None,
        emb_label=["barcode"],
        forward_batch_size=8,
        nproc=1,
        token_dictionary_file=p["checkpoint"]["dictionaries"]["token"],
    )
    table = extractor.extract_embs(
        p["checkpoint"]["checkpoint_dir"], str(tmp_path / "cells.dataset"), str(tmp_path), "embs"
    )
    official = table.set_index("barcode").loc[[str(b) for b in adata.obs_names]].to_numpy()

    ours = _embedder(tmp_path, batch_size=8).embed(adata)
    assert ours.shape == official.shape == (24, 1152)
    # Same cells and batch size; the official code builds batches after sorting by length too.
    np.testing.assert_allclose(ours, official.astype(np.float64), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_embeddings_do_not_depend_on_batch_composition(tmp_path: Path) -> None:
    adata = _cells("d2-immune", 40, seed=2)
    a = _embedder(tmp_path / "a", batch_size=16).embed(adata)
    b = _embedder(tmp_path / "b", batch_size=3).embed(adata[::-1].copy())[::-1]
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
    assert np.abs(a - b).max() < 1e-2 * np.abs(a).max()
