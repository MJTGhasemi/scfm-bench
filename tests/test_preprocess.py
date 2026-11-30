import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from scfm_bench.data.schema import COUNTS_LAYER
from scfm_bench.models.preprocess import ExpressionPreprocessor, log_normalize


def _from_counts(counts: np.ndarray) -> AnnData:
    matrix = sparse.csr_matrix(counts.astype(np.int32))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(counts.shape[0])])
    var = pd.DataFrame(index=[f"g{j}" for j in range(counts.shape[1])])
    return AnnData(X=matrix.copy(), obs=obs, var=var, layers={COUNTS_LAYER: matrix})


def test_log_normalize_matches_a_hand_computed_case() -> None:
    adata = _from_counts(np.array([[1, 3, 0], [0, 5, 5]]))
    expected = np.log1p(np.array([[2500.0, 7500.0, 0.0], [0.0, 5000.0, 5000.0]]))
    np.testing.assert_allclose(log_normalize(adata, 1e4).toarray(), expected, rtol=1e-6)


def test_log_normalize_rejects_a_cell_without_counts() -> None:
    with pytest.raises(ValueError, match="1 cells have no counts"):
        log_normalize(_from_counts(np.array([[1, 2], [0, 0]])), 1e4)


def test_fit_selects_genes_and_scaling_from_the_fitted_cells_only(adata: AnnData) -> None:
    train, other = adata[:300].copy(), adata[300:].copy()
    fitted = ExpressionPreprocessor(50, scale=True).fit(train)
    assert len(fitted.genes_) == 50
    assert fitted.mean_ is not None

    # The fitted state is a function of the fitted cells: refitting on the same cells
    # gives it again, and transforming other cells does not change it.
    genes, mean = list(fitted.genes_), fitted.mean_.copy()
    transformed = fitted.transform(other)
    assert fitted.genes_ == genes
    np.testing.assert_array_equal(fitted.mean_, mean)
    again = ExpressionPreprocessor(50, scale=True).fit(train)
    assert again.genes_ == genes

    # Training features are centred; features of other cells are not.
    assert np.abs(fitted.transform(train).mean(axis=0)).max() < 1e-4
    assert np.abs(transformed.mean(axis=0)).max() > 1e-3
    # Different cells give a different fit, so the check above can fail.
    assert ExpressionPreprocessor(50, scale=True).fit(other).genes_ != genes


def test_transform_of_a_cell_does_not_depend_on_the_other_cells(adata: AnnData) -> None:
    fitted = ExpressionPreprocessor(50, scale=True).fit(adata[:300].copy())
    together = fitted.transform(adata[300:320].copy())
    alone = fitted.transform(adata[305:306].copy())
    np.testing.assert_allclose(together[5:6], alone, rtol=1e-6)


def test_genes_without_counts_in_the_fitted_cells_are_never_selected() -> None:
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(40, 30))
    counts[:, :10] = 0
    fitted = ExpressionPreprocessor(30, scale=False).fit(_from_counts(counts))
    assert set(fitted.genes_) == {f"g{j}" for j in range(10, 30)}


def test_scaling_is_clipped_and_constant_genes_do_not_divide_by_zero() -> None:
    rng = np.random.default_rng(1)
    counts = rng.poisson(3.0, size=(60, 12)) + 1
    fitted = ExpressionPreprocessor(12, scale=True, max_value=1.5).fit(_from_counts(counts))
    out = fitted.transform(_from_counts(counts * 50))
    assert np.isfinite(out).all()
    assert np.abs(out).max() <= 1.5


def test_transform_before_fit_and_missing_genes_fail(adata: AnnData) -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        ExpressionPreprocessor(10, scale=True).transform(adata)
    fitted = ExpressionPreprocessor(10, scale=False).fit(adata)
    keep = [g for g in adata.var_names if g != fitted.genes_[0]]
    with pytest.raises(ValueError, match="lack genes selected during fit"):
        fitted.transform(adata[:, keep].copy())
