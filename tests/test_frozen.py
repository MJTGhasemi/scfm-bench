"""Stage 9 frozen models without their environments: inputs, keys, cache lock, heads."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

from scfm_bench.config import read_yaml_mapping
from scfm_bench.data.schema import BATCH_COL, COUNTS_LAYER, LABEL_COL
from scfm_bench.models.frozen.driver import STEPS_FILE, fill_cache
from scfm_bench.models.frozen.export import embed_input
from scfm_bench.models.frozen.inputs import EmbedInput
from scfm_bench.models.registry import MODEL_KINDS
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache
from scfm_bench.models.transcriptformer.settings import TfEmbedSettings, assay_labels, tf_key
from scfm_bench.models.uce.settings import uce_key

REPO = Path(__file__).resolve().parents[1]
FAMILIES = ("uce", "transcriptformer")
CONFIG_DATASETS = ("d1-pancreas", "d2-immune", "d3-ms", "d4-pbmc")


def _params(family: str, regime: str, cache_dir: Path | None = None) -> dict:
    params = read_yaml_mapping(REPO / f"configs/models/{family}_{regime}.yaml")["params"]
    if cache_dir is not None:
        params["embedding"]["cache_dir"] = str(cache_dir)
    return params


def _adata(n: int = 60) -> AnnData:
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.poisson(2.0, size=(n, 6)).astype(np.float32))
    adata = AnnData(X=counts, layers={COUNTS_LAYER: counts})
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var["gene_symbol"] = [f"G{j}" for j in range(6)]
    adata.var["ensembl_id"] = [f"E{j}" for j in range(5)] + [""]
    adata.obs[BATCH_COL] = ["indrop", "celseq2"] * (n // 2)
    adata.obs[LABEL_COL] = ["a" if i % 3 else "b" for i in range(n)]
    return adata


def test_export_round_trips_and_has_no_labels(tmp_path: Path) -> None:
    adata = _adata()
    cells = embed_input(adata, "d1-pancreas")
    path = tmp_path / "cells.npz"
    cells.save(path)
    back = EmbedInput.load(path)
    assert back.barcodes == cells.barcodes
    assert back.ensembl_ids == cells.ensembl_ids
    assert (back.counts != cells.counts).nnz == 0
    with np.load(path) as stored:
        assert set(stored.files) == {
            "dataset", "barcodes", "batches", "symbols", "ensembl_ids",
            "data", "indices", "indptr", "shape",
        }  # fmt: skip
    picked = back.rows([3, 1])
    assert picked.barcodes == ["cell3", "cell1"]
    np.testing.assert_array_equal(picked.counts.toarray(), cells.counts[[3, 1]].toarray())


def test_inputs_refuse_fractions_and_repeated_barcodes() -> None:
    def make(barcodes: list[str], value: float) -> EmbedInput:
        return EmbedInput(
            "d", barcodes, ["b", "b"], ["G"], ["E"], sparse.csr_matrix([[value], [1.0]])
        )

    make(["x", "y"], 2.0)
    with pytest.raises(ValueError, match="integers"):
        make(["x", "y"], 0.5)
    with pytest.raises(ValueError, match="unique"):
        make(["x", "x"], 2.0)


def test_every_batch_of_every_dataset_has_an_assay_label() -> None:
    settings = TfEmbedSettings.model_validate(_params("transcriptformer", "knn")["embedding"])
    assert set(settings.assays) == set(CONFIG_DATASETS)
    for name in CONFIG_DATASETS:
        data = read_yaml_mapping(REPO / f"configs/datasets/{name.replace('-', '_')}.yaml")
        if "batch_map" in data:
            assert set(settings.assays[name]) == set(data["batch_map"].values())
    cells = embed_input(_adata(), "d1-pancreas")
    assert assay_labels(settings, cells)[:2] == ["inDrop", "CEL-seq2"]
    other = EmbedInput(
        "d1-pancreas", ["x"], ["new"], cells.symbols, cells.ensembl_ids, cells.counts[:1]
    )
    with pytest.raises(ValueError, match="no assay label"):
        assay_labels(settings, other)


@pytest.mark.parametrize("family", FAMILIES)
def test_knn_and_probe_share_embeddings_and_scgpts_grids(family: str) -> None:
    knn, probe = _params(family, "knn"), _params(family, "probe")
    assert knn["checkpoint"] == probe["checkpoint"]
    assert knn["embedding"] == probe["embedding"]
    for regime, params in (("knn", knn), ("probe", probe)):
        scgpt = read_yaml_mapping(REPO / f"configs/models/scgpt_{regime}.yaml")["params"]
        assert params["grid"] == scgpt["grid"]
        assert params.get("max_iter_lbfgs") == scgpt.get("max_iter_lbfgs")


class _Fake:
    """An embedder with the real cache key and made-up vectors that separate the labels."""

    def __init__(self, model, family: str) -> None:
        self.model, self.family, self.calls = model, family, 0

    def key(self, cells: EmbedInput):
        s = self.model.settings
        make = uce_key if self.family == "uce" else tf_key
        return make(s.checkpoint, s.embedding, cells)

    def embed(self, cells: EmbedInput) -> np.ndarray:
        self.calls += len(cells.barcodes)
        ids = np.asarray([int(b.removeprefix("cell")) for b in cells.barcodes])
        noise = np.random.default_rng(0).normal(size=(1000, 4))[ids]
        return (noise + 8 * (ids % 3 == 0)[:, None]).astype(np.float32)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("regime", ["knn", "probe"])
def test_heads_read_only_the_cache(family: str, regime: str, tmp_path: Path) -> None:
    adata = _adata()
    params = _params(family, regime, tmp_path)
    model = MODEL_KINDS[f"{family}_{regime}"](params, seed=0)
    train, val, test = adata[:30], adata[30:45], adata[45:]
    with pytest.raises(ValueError, match="run the embedding step"):
        model.fit(train, val)
    fake = _Fake(model, family)
    cells = embed_input(adata, "d1-pancreas")
    first = fill_cache(fake, cells, tmp_path, chunk=16)
    assert first["cells_embedded"] == 60
    assert fill_cache(fake, cells, tmp_path)["cells_embedded"] == 0
    assert fake.calls == 60
    assert len((Path(first["cache_dir"]) / STEPS_FILE).read_text().splitlines()) == 1
    model.fit(train, val)
    predicted = np.asarray(model.classes_)[model.predict_proba(test).argmax(axis=1)]
    assert (predicted == test.obs[LABEL_COL].to_numpy()).mean() > 0.9
    assert model.embedder.info["cells_embedded"] == 0


def test_parallel_writers_do_not_lose_rows(tmp_path: Path) -> None:
    def write(i: int) -> None:
        cache = EmbeddingCache(tmp_path, "key")
        cache.add([f"c{i}"], np.full((1, 3), i, dtype=np.float32), {"m": 1})

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(24)))
    cache = EmbeddingCache(tmp_path, "key")
    rows = cache.lookup([f"c{i}" for i in range(24)])
    np.testing.assert_array_equal(rows[:, 0], np.arange(24))


def test_a_read_only_process_cannot_write_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = EmbeddingCache(tmp_path, "key")
    cache.add(["a"], np.ones((1, 3), dtype=np.float32), {"m": 1})
    monkeypatch.setenv("SCFM_EMBED_CACHE_READONLY", "1")
    with pytest.raises(RuntimeError, match="may not write"):
        cache.add(["b"], np.ones((1, 3), dtype=np.float32), {"m": 1})
    assert cache.missing(["a", "b"]) == ["b"]
    np.testing.assert_array_equal(cache.lookup(["a"]), np.ones((1, 3), dtype=np.float32))


def test_a_seal_needs_every_cell_and_catches_a_changed_cache(tmp_path: Path) -> None:
    from scfm_bench.models.frozen.seal import seal, seal_name, verify

    cache = EmbeddingCache(tmp_path / "emb", "key")
    cache.add(["a", "b"], np.ones((2, 3), dtype=np.float32), {"m": 1})
    seals = tmp_path / "sealed"
    name = seal_name("scgpt", "d4-pbmc", 3)
    assert name == "scgpt__d4-pbmc__seed3"
    assert seal_name("uce", "d1-pancreas") == "uce__d1-pancreas"
    with pytest.raises(ValueError, match="1 of 3 cells"):
        seal(name, cache.directory, ["a", "b", "c"], seals)
    with pytest.raises(ValueError, match="no seal"):
        verify(name, seals)
    record = seal(name, cache.directory, ["a", "b"], seals)
    assert (record["cells_stored"], record["dim"]) == (2, 3)
    assert verify(name, seals) == record
    assert seal(name, cache.directory, ["a"], seals) == record  # sealing again is a no-op
    cache.add(["c"], np.ones((1, 3), dtype=np.float32), {"m": 1})
    with pytest.raises(ValueError, match="SHA-256"):
        verify(name, seals)
    with pytest.raises(ValueError, match="must not change"):
        seal(name, cache.directory, ["a", "b", "c"], seals)


def test_a_seal_refuses_a_non_finite_embedding(tmp_path: Path) -> None:
    from scfm_bench.models.frozen.seal import seal

    cache = EmbeddingCache(tmp_path / "emb", "key")
    cache.add(["a"], np.full((1, 3), np.nan, dtype=np.float32), {"m": 1})
    with pytest.raises(ValueError, match="non-finite"):
        seal("x", cache.directory, ["a"], tmp_path / "sealed")
