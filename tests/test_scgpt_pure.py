"""scGPT adapter logic that needs neither torch nor scgpt: genes, cache, weights, seeds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from scfm_bench.config import read_yaml_mapping
from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.models.scgpt import genes as gm
from scfm_bench.models.scgpt.embed_cache import EmbeddingCache, embedding_key
from scfm_bench.models.scgpt.models import ScGptFineTuneModel, balanced_weights, select_hvgs_raw
from scfm_bench.models.scgpt.tokens import cell_seed, pad_tokens

VOCAB = {"A": 0, "B": 1, "C": 2, "<pad>": 3}
GENE_INFO = {"ENSG1": "A", "ENSG2": "B", "ENSG3": "B", "ENSG4": "Z"}


def _adata(var_names: list[str], ensembl: list[str], counts: list[list[int]]) -> AnnData:
    matrix = sparse.csr_matrix(np.asarray(counts, dtype=np.float32))
    adata = AnnData(X=matrix, layers={COUNTS_LAYER: matrix})
    adata.var_names = var_names
    adata.var[gm.ENSEMBL_COL] = ensembl
    adata.var[gm.SYMBOL_COL] = var_names
    adata.obs_names = [f"c{i}" for i in range(len(counts))]
    return adata


def test_symbol_route_matches_vocab_by_name() -> None:
    adata = _adata(["A", "X", "C"], ["ENSG1", "", "ENSG9"], [[1, 2, 3]])
    assert gm.gene_route(adata) == "symbol"
    assert gm.gene_tokens(adata, VOCAB, GENE_INFO) == ["A", None, "C"]


def test_ensembl_route_goes_through_gene_info() -> None:
    ids = ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG5"]
    adata = _adata(ids, ids, [[1, 2, 3, 4, 5]])
    assert gm.gene_route(adata) == "ensembl"
    # ENSG4 maps to a name outside the vocab, ENSG5 to nothing.
    assert gm.gene_tokens(adata, VOCAB, GENE_INFO) == ["A", "B", "B", None, None]


def test_collapse_sums_genes_sharing_a_token_per_cell() -> None:
    ids = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
    adata = _adata(ids, ids, [[1, 2, 3, 4], [0, 5, 0, 1]])
    tokens = gm.gene_tokens(adata, VOCAB, GENE_INFO)
    collapsed = gm.collapse_counts(adata, tokens)
    assert collapsed.tokens == ["A", "B"]
    np.testing.assert_array_equal(collapsed.counts.toarray(), [[1, 5], [0, 5]])


def test_collapse_refuses_a_dataset_with_no_vocab_gene() -> None:
    adata = _adata(["X"], [""], [[1]])
    with pytest.raises(ValueError, match="no gene"):
        gm.collapse_counts(adata, [None])


def test_coverage_report_counts_shares() -> None:
    ids = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
    adata = _adata(ids, ids, [[1, 2, 3, 4]])
    report = gm.coverage_report(adata, gm.gene_tokens(adata, VOCAB, GENE_INFO))
    assert report["n_matched"] == 3
    assert report["share_counts_matched"] == pytest.approx(6 / 10)
    assert report["n_genes_sharing_a_token"] == 2
    assert report["share_counts_on_shared_tokens"] == pytest.approx(5 / 10)


def test_read_gene_info_rejects_duplicated_ids(tmp_path: Path) -> None:
    path = tmp_path / "gene_info.csv"
    pd.DataFrame({"feature_id": ["E1", "E1"], "feature_name": ["A", "B"]}).to_csv(path)
    with pytest.raises(ValueError, match="more than once"):
        gm.read_gene_info(path)


def test_cell_seed_depends_on_seed_and_barcode_only() -> None:
    assert cell_seed(0, "AAAC") == cell_seed(0, "AAAC")
    assert cell_seed(0, "AAAC") != cell_seed(1, "AAAC")
    assert cell_seed(0, "AAAC") != cell_seed(0, "AAAG")
    assert 0 <= cell_seed(3, "x") < 2**32


def test_pad_tokens_pads_to_the_longest_cell() -> None:
    cells = [
        (np.array([9, 1], dtype=np.int64), np.array([-2.0, 3.0], dtype=np.float32)),
        (np.array([9], dtype=np.int64), np.array([-2.0], dtype=np.float32)),
    ]
    genes, values = pad_tokens(cells, pad_id=7, pad_value=-2.0)
    np.testing.assert_array_equal(genes, [[9, 1], [9, 7]])
    np.testing.assert_array_equal(values, [[-2.0, 3.0], [-2.0, -2.0]])


def test_embedding_cache_round_trip_and_append(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path, embedding_key({"seed": 0}, ["A", "B"]))
    assert cache.missing(["c1", "c2"]) == ["c1", "c2"]
    cache.add(["c1"], np.array([[1.0, 0.0]], dtype=np.float32), {"seed": 0})
    cache.add(["c2"], np.array([[0.0, 1.0]], dtype=np.float32), {"seed": 0})
    assert cache.missing(["c2", "c3"]) == ["c3"]
    np.testing.assert_array_equal(cache.lookup(["c2", "c1"]), [[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="already cached"):
        cache.add(["c1"], np.zeros((1, 2), dtype=np.float32), {"seed": 0})
    with pytest.raises(KeyError):
        cache.lookup(["c3"])


def test_embedding_key_changes_with_settings_and_genes() -> None:
    base = embedding_key({"seed": 0}, ["A"])
    assert base != embedding_key({"seed": 1}, ["A"])
    assert base != embedding_key({"seed": 0}, ["A", "B"])


def test_balanced_weights_match_scikit_learn() -> None:
    from sklearn.utils.class_weight import compute_class_weight

    labels = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
    expected = compute_class_weight("balanced", classes=np.arange(3), y=labels)
    np.testing.assert_allclose(balanced_weights(labels, 3), expected)
    with pytest.raises(ValueError, match="at least one"):
        balanced_weights(np.array([0, 0], dtype=np.int64), 2)


def test_seurat_hvgs_work_on_a_few_dozen_cells_and_skip_unexpressed_genes() -> None:
    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(0.5, 2.0, size=200), size=(40, 200)).astype(np.float32)
    counts[:, 7] = 0  # never expressed
    names = [f"g{i}" for i in range(200)]
    hvgs = select_hvgs_raw(sparse.csr_matrix(counts), names, 50, "seurat")
    assert len(hvgs) == 50
    assert "g7" not in hvgs
    assert hvgs == [g for g in names if g in set(hvgs)]  # input order kept
    with pytest.raises(ValueError, match="hvg_flavor"):
        select_hvgs_raw(sparse.csr_matrix(counts), names, 50, "cell_ranger")


def _finetune_model(config: str, k: int | None) -> ScGptFineTuneModel:
    params = read_yaml_mapping(Path("configs/models") / config)["params"]
    model = ScGptFineTuneModel(params, seed=0)
    model.few_shot_k = k
    return model


def test_main_r3_few_shot_runs_a_fixed_step_count() -> None:
    model = _finetune_model("scgpt_finetune.yaml", k=5)
    assert model._schedule(n_train=50, few_shot=True) == (2000, 200)
    assert model._schedule(n_train=5000, few_shot=True) == (2000, 200)


def test_default_variant_trains_ten_epochs_at_every_size() -> None:
    model = _finetune_model("scgpt_finetune_default.yaml", k=5)
    # 50 cells, batch 32: 2 steps per epoch, 10 epochs, decay every epoch.
    assert model._schedule(n_train=50, few_shot=True) == (20, 2)
    assert model._schedule(n_train=50, few_shot=False) == (20, 2)
    assert model._schedule(n_train=6597, few_shot=False) == (2070, 207)


def test_default_variant_is_the_tutorial_setting_with_one_candidate() -> None:
    main = read_yaml_mapping(Path("configs/models/scgpt_finetune.yaml"))["params"]
    default = read_yaml_mapping(Path("configs/models/scgpt_finetune_default.yaml"))["params"]
    assert default["grid"] == {"lr": [0.0001], "class_weight": [None]}
    assert default["few_shot_steps"] is None
    assert (default["epochs"], default["batch_size"], default["schedule_ratio"]) == (10, 32, 0.9)
    differing = {key for key in main if main[key] != default.get(key)}
    assert differing == {"grid", "few_shot_steps"}
