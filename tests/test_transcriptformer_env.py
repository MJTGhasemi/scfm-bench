"""Fidelity checks that need the TranscriptFormer environment, a GPU and exported cells.

Run with `make test-transcriptformer`. They compare the adapter with the package's
`run_inference` and with the reference embeddings shipped in its repository, on training
and validation cells. No label is read: the exported files hold none.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip("transcriptformer")

from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.transcriptformer.embed import TfEmbedder, from_config, official_config
from scfm_bench.models.transcriptformer.settings import assay_labels

REPO = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("SCFM_EMBED_INPUTS", "/root/embed_inputs"))
SOURCE = Path(
    os.environ.get("TF_SOURCE", "/workspace/vendor/transcriptformer-src-c943a89")
)  # tag v0.6.1; the package on PyPI has no test data
DATASETS = ("d1-pancreas", "d2-immune", "d3-ms", "d4-pbmc")
pytestmark = [pytest.mark.transcriptformer, pytest.mark.gpu]


@pytest.fixture(scope="module")
def embedder() -> TfEmbedder:
    return from_config(REPO / "configs/models/transcriptformer_knn.yaml")


def _cells(dataset: str, n: int, seed: int) -> EmbedInput:
    cells = EmbedInput.load(INPUTS / f"{dataset}.trainval.npz")
    return cells.rows(np.random.default_rng(seed).choice(len(cells.barcodes), n, replace=False))


def _report(name: str, ours: np.ndarray, theirs: np.ndarray) -> float:
    cosine = (ours * theirs).sum(1) / np.linalg.norm(ours, axis=1) / np.linalg.norm(theirs, axis=1)
    worst = float(np.abs(ours - theirs).max())
    print(f"{name}: max abs {worst:.3g} (values up to {np.abs(theirs).max():.3g}), "
          f"min cosine {cosine.min():.8f}")  # fmt: skip
    return float(cosine.min())


def test_embeddings_equal_the_shipped_reference(embedder) -> None:
    import anndata as ad

    data = ad.read_h5ad(SOURCE / "test/data/human_val.h5ad")
    reference = ad.read_h5ad(
        SOURCE / "test/data/reference_embeddings/embeddings_sapiens_human.h5ad"
    )
    n = 256
    assert reference.n_obs == data.n_obs
    layer = data.raw if data.raw is not None else data
    labels = data.obs["assay"].astype(str).tolist()[:n]
    cells = EmbedInput(
        dataset="human-val", barcodes=[str(i) for i in range(n)], batches=labels,
        symbols=[""] * layer.n_vars, ensembl_ids=layer.var["ensembl_id"].astype(str).tolist(),
        counts=sparse.csr_matrix(layer.X[:n]),
    )  # fmt: skip
    vocabulary = embedder.aux_vocab["assay"]
    mapping = {a: a if a in vocabulary else "unknown" for a in set(labels)}
    before = embedder.settings
    embedder.settings = before.model_copy(update={"assays": {"human-val": mapping}})
    try:
        ours = embedder.embed(cells)
    finally:
        embedder.settings = before
    theirs = np.asarray(reference.obsm["embeddings"][:n], dtype=np.float32)
    assert _report("shipped reference", ours, theirs) > 0.9999


@pytest.mark.parametrize("dataset", ["d1-pancreas", "d4-pbmc"])
def test_embeddings_equal_run_inference(embedder, dataset, tmp_path, monkeypatch) -> None:
    import anndata as ad
    from transcriptformer.model.inference import run_inference

    cells = _cells(dataset, 24, seed=1)
    ours = embedder.embed(cells)
    named = np.flatnonzero([bool(e) for e in cells.ensembl_ids])
    adata = ad.AnnData(sparse.csr_matrix(cells.counts[:, named].astype(np.float32)))
    adata.obs_names = cells.barcodes
    adata.obs["assay"] = assay_labels(embedder.settings, cells)
    adata.var["ensembl_id"] = [cells.ensembl_ids[j] for j in named]
    monkeypatch.chdir(tmp_path)  # Lightning writes its logs to the working directory
    cfg = official_config(embedder.ckpt, embedder.settings)
    cfg.model.inference_config.load_checkpoint = str(
        embedder.ckpt.checkpoint_dir / "model_weights.pt"
    )
    cfg.model.data_config.use_raw = None  # the command line's "auto"
    theirs = run_inference(cfg, data_files=[adata]).obsm["embeddings"]
    assert _report(f"{dataset} run_inference", ours, theirs) > 0.99999


@pytest.mark.parametrize("dataset", DATASETS)
def test_embeddings_do_not_depend_on_batch_or_file(embedder, dataset) -> None:
    cells = _cells(dataset, 40, seed=2)
    full = embedder.embed(cells)
    order = list(range(39, -1, -3))
    part = embedder.embed(cells.rows(order))
    assert _report(f"{dataset} other batches", part, full[order]) > 0.99999
    keep = embedder.columns(cells)
    share = cells.counts[:, keep].sum() / cells.counts.sum()
    print(f"{dataset}: {len(keep)} of {len(cells.ensembl_ids)} genes, {share:.4f} of counts")
    assert share > 0.5
