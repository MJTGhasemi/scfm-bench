from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scfm_bench.analysis import followups as fu
from scfm_bench.models.geneformer.models import GeneformerKnnParams, unit_length
from scfm_bench.splits.files import read_split
from scfm_bench.splits.split import Split


def test_unit_length_rows_and_zero_rows() -> None:
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert np.allclose(unit_length(x), [[0.6, 0.8], [0.0, 0.0]])


def test_normalize_is_off_unless_asked() -> None:
    assert GeneformerKnnParams.model_fields["normalize"].default is False


def test_balanced_subsample_caps_each_class() -> None:
    labels = pd.Series(["a"] * 30 + ["b"] * 5, index=[f"c{i}" for i in range(35)])
    chosen = fu.balanced_subsample(labels, 10, np.random.default_rng(0))
    counts = labels[chosen].value_counts()
    assert counts["a"] == 10
    assert counts["b"] == 5
    assert len(set(chosen)) == 15


def test_random_subsample_has_the_requested_size() -> None:
    labels = pd.Series(["a"] * 30, index=[f"c{i}" for i in range(30)])
    chosen = fu.random_subsample(labels, 12, np.random.default_rng(0))
    assert len(set(chosen)) == 12
    assert set(chosen) <= set(labels.index)


def test_written_split_dir_reads_back_through_the_hash_check(tmp_path: Path) -> None:
    source = Path("data/splits/d1-pancreas")  # committed split metadata, no data needed
    split = Split("s", ("t1", "t2"), ("v1",), ("x1", "x2", "x3"))
    fu.write_split_dir(source, tmp_path / "new", split)
    back = read_split(tmp_path / "new", "ood")
    assert set(back.train) == {"t1", "t2"}
    assert set(back.test) == {"x1", "x2", "x3"}


def test_unknown_d3_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        fu.d3_variant_splits("other")
