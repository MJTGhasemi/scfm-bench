"""Geneformer adapter logic that needs neither torch nor geneformer: genes, tokens, heads."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

from scfm_bench.config import read_yaml_mapping
from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.models.geneformer import genes as gm
from scfm_bench.models.geneformer.models import (
    GeneformerKnnModel,
    GeneformerProbeModel,
    knn_head,
    probe_head,
)
from scfm_bench.models.geneformer.tokens import RankSettings, rank_value_tokens
from scfm_bench.models.scgpt.models import ScGptKnnModel, ScGptProbeModel

REPO = Path(__file__).resolve().parents[1]
TOKENS = {"<pad>": 0, "<mask>": 1, "<cls>": 2, "<eos>": 3, "G1": 4, "G2": 5, "G3": 6, "G4": 7}
MEDIANS = {"G1": 1.0, "G2": 2.0, "G3": 0.5, "G4": 1.0}
# Dataset IDs E1..E6: E2 and E5 both map to G2 (summed), E6 maps outside the vocabulary.
MAPPING = {"E1": "G1", "E2": "G2", "E3": "G3", "E4": "G4", "E5": "G2", "E6": "X9"}


def _dicts(tmp_path: Path) -> gm.GeneDictionaries:
    paths, sha = {}, {}
    for key, obj in (("token", TOKENS), ("median", MEDIANS), ("mapping", MAPPING)):
        path = tmp_path / f"{key}.pkl"
        path.write_bytes(pickle.dumps(obj))
        paths[key], sha[key] = path, gm.file_sha256(path)
    return gm.GeneDictionaries.load(paths, sha)


def _adata(ensembl: list[str], counts: list[list[float]]) -> AnnData:
    matrix = sparse.csr_matrix(np.asarray(counts, dtype=np.float32))
    adata = AnnData(X=matrix, layers={COUNTS_LAYER: matrix})
    adata.var_names = [f"g{j}" for j in range(len(ensembl))]
    adata.var[gm.ENSEMBL_COL] = ensembl
    adata.obs_names = [f"c{i}" for i in range(len(counts))]
    return adata


def test_dictionary_hash_mismatch_is_refused(tmp_path: Path) -> None:
    d = _dicts(tmp_path)
    assert d.mapping == {k: v for k, v in MAPPING.items() if v in TOKENS}
    paths = {k: tmp_path / f"{k}.pkl" for k in ("token", "median", "mapping")}
    sha = {k: gm.file_sha256(p) for k, p in paths.items()}
    sha["median"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        gm.GeneDictionaries.load(paths, sha)


def test_columns_follow_the_official_order_and_sum_shared_genes(tmp_path: Path) -> None:
    d = _dicts(tmp_path)
    # e2 and e5 share G2; "" and E6 have no vocabulary target; ids are upper-cased first.
    adata = _adata(
        ["E2", "", "e1", "E6", "E5", "E3"],
        [[1, 9, 2, 9, 3, 4], [0, 9, 0, 9, 5, 0]],
    )
    targets = gm.gene_targets(adata, d)
    assert targets == ["G2", None, "G1", None, "G2", "G3"]
    cols = gm.token_columns(targets, d)
    # Unshared genes first in dataset order, then shared ones in order of first appearance.
    assert cols.genes == ["G1", "G3", "G2"]
    assert cols.sources == [[2], [5], [0, 4]]
    assert cols.n_collapsed == 2
    counts = gm.column_counts(adata, cols).toarray()
    np.testing.assert_array_equal(counts, [[2, 4, 4], [0, 0, 5]])
    np.testing.assert_array_equal(gm.total_counts(adata), [28, 23])


def test_no_vocabulary_gene_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no gene"):
        gm.token_columns([None, None], _dicts(tmp_path))


SETTINGS = RankSettings(cls_id=2, eos_id=3, max_len=6)


def test_rank_value_tokens_order_by_median_scaled_value() -> None:
    counts = sparse.csr_matrix(np.array([[4.0, 0.0, 1.0, 2.0]]))
    medians = np.array([4.0, 1.0, 0.25, 1.0])  # scaled: 1, -, 4, 2
    ids = np.array([10, 11, 12, 13])
    (tokens,) = rank_value_tokens(counts, np.array([7.0]), ids, medians, SETTINGS)
    np.testing.assert_array_equal(tokens, [2, 12, 13, 10, 3])


def test_rank_value_tokens_ignore_library_size_and_truncate() -> None:
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.integers(0, 5, size=(20, 30)).astype(float))
    ids = np.arange(100, 130)
    medians = rng.uniform(0.5, 3, size=30)
    a = rank_value_tokens(counts, np.full(20, 100.0), ids, medians, SETTINGS)
    b = rank_value_tokens(counts, np.full(20, 5000.0), ids, medians, SETTINGS)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
        assert len(x) <= SETTINGS.max_len
        assert x[0] == 2
        assert x[-1] == 3


def test_ties_keep_numpys_argsort_order() -> None:
    # Equal scaled values: the order is whatever np.argsort(-values) gives, as officially.
    # Long enough that numpy's default sort is not stable, so the test sees a difference.
    row = np.random.default_rng(1).integers(1, 4, size=300).astype(float)
    scaled = row / 11 * 10_000
    official = np.argsort(-scaled)
    assert not np.array_equal(official, np.argsort(-scaled, kind="stable"))
    ids = np.arange(1000, 1300)
    settings = RankSettings(cls_id=2, eos_id=3, max_len=400)
    counts = sparse.csr_matrix(row[None, :])
    (tokens,) = rank_value_tokens(counts, np.array([11.0]), ids, np.ones(300), settings)
    np.testing.assert_array_equal(tokens[1:-1], ids[official])


def test_cell_without_vocabulary_counts_is_an_error() -> None:
    counts = sparse.csr_matrix(np.array([[0.0, 0.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="no expressed gene"):
        rank_value_tokens(counts, np.array([5.0, 5.0]), np.array([4, 5]), np.ones(2), SETTINGS)


def _features() -> tuple[np.ndarray, list[str], np.ndarray]:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 8))
    y = ["a" if v > 0 else "b" for v in X[:, 0] + 0.3 * rng.normal(size=60)]
    return X, y, rng.normal(size=(15, 8))


def test_heads_equal_scgpt_heads() -> None:
    """The heads must stay scGPT R1's and R2's, so the two models are compared fairly."""
    X, y, X_new = _features()
    knn_params = read_yaml_mapping(REPO / "configs/models/scgpt_knn.yaml")["params"]
    scgpt_knn = ScGptKnnModel(knn_params, seed=0)
    scgpt_knn.few_shot_k = 5
    ours = knn_head(X, y, 10, 5).predict_proba(X_new)
    theirs = scgpt_knn._fit_estimator(X, y, {"n_neighbors": 10}).predict_proba(X_new)
    np.testing.assert_array_equal(ours, theirs)

    probe_params = read_yaml_mapping(REPO / "configs/models/scgpt_probe.yaml")["params"]
    scgpt_probe = ScGptProbeModel(probe_params, seed=4)
    candidate = {"C": 0.1, "class_weight": "balanced"}
    ours = probe_head(X, y, candidate, 1000, 4).predict_proba(X_new)
    theirs = scgpt_probe._fit_estimator(X, y, candidate).predict_proba(X_new)
    np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("regime", ["knn", "probe"])
def test_geneformer_grids_equal_scgpt_grids(regime: str) -> None:
    gf = read_yaml_mapping(REPO / f"configs/models/geneformer_{regime}.yaml")["params"]
    sg = read_yaml_mapping(REPO / f"configs/models/scgpt_{regime}.yaml")["params"]
    assert gf["grid"] == sg["grid"]
    assert gf.get("max_iter_lbfgs") == sg.get("max_iter_lbfgs")
    gf_exp = read_yaml_mapping(REPO / f"configs/experiment_geneformer_{regime}.yaml")
    sg_exp = read_yaml_mapping(REPO / f"configs/experiment_scgpt_{regime}.yaml")
    assert {k: v for k, v in gf_exp.items() if k != "models"} == {
        k: v for k, v in sg_exp.items() if k != "models"
    }
    model = GeneformerKnnModel if regime == "knn" else GeneformerProbeModel
    model(gf, seed=0)  # validates
