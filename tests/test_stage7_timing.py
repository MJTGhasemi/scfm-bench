"""The B1 notes of the cost table: penalty naming and the empty cases (no data needed)."""

from pathlib import Path

from scfm_bench.analysis import timing


def test_penalty_names() -> None:
    assert timing._penalty(0.0) == "L2"
    assert timing._penalty(1.0) == "L1"


def test_single_fits_without_follow_up_runs_is_empty(tmp_path: Path) -> None:
    assert timing.b1_single_fits(tmp_path).empty


def test_search_without_b1_runs_is_empty(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    assert timing.b1_search(tmp_path).empty
