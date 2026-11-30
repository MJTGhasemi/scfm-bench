import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scfm_bench.config import ModelConfig
from scfm_bench.models.base import CellTypeModel, FloatArray
from scfm_bench.models.majority import MajorityClassModel
from scfm_bench.models.registry import build_model


def _labelled(labels: list[str]) -> AnnData:
    obs = pd.DataFrame({"cell_type": labels}, index=[f"c{i}" for i in range(len(labels))])
    return AnnData(X=np.zeros((len(labels), 2)), obs=obs)


def test_majority_matches_hand_computed_priors() -> None:
    model = MajorityClassModel({}, seed=0)
    model.fit(_labelled(["T", "B", "T", "NK", "T", "B"]))
    assert model.classes_ == ["B", "NK", "T"]

    query = _labelled(["?", "?"])
    np.testing.assert_allclose(model.predict_proba(query), [[2 / 6, 1 / 6, 3 / 6]] * 2)
    assert model.predict(query) == ["T", "T"]


def test_majority_tie_resolves_to_first_class_by_name() -> None:
    model = MajorityClassModel({}, seed=0)
    model.fit(_labelled(["b", "a", "b", "a"]))
    assert model.predict(_labelled(["?"])) == ["a"]


def test_majority_predict_before_fit_fails() -> None:
    with pytest.raises(RuntimeError, match="before fit"):
        MajorityClassModel({}, seed=0).predict_proba(_labelled(["?"]))


def test_majority_has_no_embeddings() -> None:
    with pytest.raises(NotImplementedError, match="does not produce embeddings"):
        MajorityClassModel({}, seed=0).embed(_labelled(["?"]))


def test_predict_rejects_wrong_probability_shape() -> None:
    class WrongShape(CellTypeModel):
        def fit(
            self, train: AnnData, val: AnnData | None = None, unlabelled: AnnData | None = None
        ) -> None:
            self.classes_ = ["a", "b"]

        def predict_proba(self, adata: AnnData) -> FloatArray:
            return np.ones((adata.n_obs, 3)) / 3

    model = WrongShape({}, seed=0)
    model.fit(_labelled(["a", "b"]))
    with pytest.raises(ValueError, match="expected \\(1, 2\\)"):
        model.predict(_labelled(["?"]))


def test_registry_builds_known_kind_and_rejects_unknown() -> None:
    model = build_model(ModelConfig(name="majority", kind="majority"), seed=3)
    assert isinstance(model, MajorityClassModel)
    assert model.seed == 3
    with pytest.raises(ValueError, match="unknown model kind 'nope'"):
        build_model(ModelConfig(name="x", kind="nope"), seed=0)
