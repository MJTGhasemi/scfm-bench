"""The post-hoc per-technology breakdown and the embedding cost table (Stage 9 additions
made after the results were seen), on synthetic predictions and synthetic pod records."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from scfm_bench.analysis import embedding_cost
from scfm_bench.data.schema import BATCH_COL
from scfm_bench.eval import score, stage9
from scfm_bench.eval import stage9_posthoc as ph
from scfm_bench.eval import stage9_tables as t9
from scfm_bench.eval.spec import GroupScoreSpec
from scfm_bench.eval.summary import to_frame

from .stage9_world import MIN_CELLS, Where, World, build_world
from .test_score import scoring_config

GROUPS = {"celseq2": "plate", "smartseq2": "plate", "dropseq": "droplet", "seqwell": "droplet"}
# Probes err more than B1 on one D1 technology and on one D4 library, less on another.
HARD, EASY = ("fluidigmc1", "pbmc1-indrops"), ("celseq2", "pbmc2-seqwell")


def spec(model: str, where: Where) -> tuple[float, str]:
    if model in t9.PROBES and where.unit in HARD:
        return 0.50, model
    if model in t9.PROBES and where.unit in EASY:
        return 0.0, model
    return 0.20, model


def write_posthoc(world: World, out_dir: Path, n_resamples: int = 200) -> pd.DataFrame:
    """The post-hoc table and its metadata, as `stage9_posthoc.main` writes them."""
    config = world.config.model_copy(update={"n_resamples": n_resamples})
    table, _ = ph.analyse(config, GROUPS, jobs=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / f"{ph.TABLE}.parquet", index=False)
    meta = {
        "git_sha": "fedcba9876543210",
        "views": int(table["view"].nunique()),
        "differences": len(table),
        "stage9_check": {"rows_compared": 11, "largest_difference": 0.0},
        "summary_check": {"values_compared": 22, "largest_difference": 0.0},
    }
    (out_dir / ph.META).write_text(json.dumps(meta))
    return table


def write_pod_records(root: Path, *, shared: bool = False) -> tuple[Path, Path]:
    """Step files, seal files and a pipeline log for one dataset of each model."""
    seals = root / "results/cache/sealed"
    seals.mkdir(parents=True)
    lines = []
    for hour, (family, cells, seconds) in enumerate(
        (("uce", 1000, [400.0, 100.0]), ("transcriptformer", 1000, [200.0]))
    ):
        cache = Path(f"results/cache/{family}_emb/abc")
        (root / cache).mkdir(parents=True)
        steps = [
            {"cells_embedded": cells // len(seconds), "seconds": s, "dataset": "d1-pancreas"}
            for s in seconds
        ]
        (root / cache / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
        seal = {
            "name": f"{family}__d1-pancreas",
            "cache_dir": str(cache),
            "cells_stored": cells,
            "dim": 8,
            "sealed_at_utc": f"2026-12-21T1{hour}:09:59+00:00",
        }
        (seals / f"{family}__d1-pancreas.json").write_text(json.dumps(seal))
        name = f"embed_{family}_d1-pancreas"
        lines += [
            f"2026-12-21T1{hour}:00:00Z [embed] start {name}",
            f"2026-12-21T1{hour}:10:00Z [embed] done {name} in 600 s",
            # A later step of the same name that embedded nothing (a relaunch).
            f"2026-12-21T2{hour}:00:00Z [embed] start {name}",
            f"2026-12-21T2{hour}:00:10Z [embed] done {name} in 10 s",
        ]
    if shared:
        lines += [
            "2026-12-21T10:05:00Z [heads] start grid_x",
            "2026-12-21T10:30:00Z [heads] done grid_x in 1500 s",
        ]
    lines.append("2026-12-21T09:00:00Z === pipeline start ===")
    log = root / "stage9d.log"
    log.write_text("\n".join(lines) + "\n")
    return seals, log


def write_cost(root: Path, out_dir: Path) -> None:
    seals, log = write_pod_records(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = embedding_cost.collect(root, seals, log, hourly_usd=0.5)
    table.to_parquet(out_dir / f"{embedding_cost.TABLE}.parquet", index=False)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return build_world(tmp_path_factory.mktemp("posthoc"), spec, n_resamples=300)


@pytest.fixture(scope="module")
def result(world: World) -> tuple[pd.DataFrame, t9.Rows]:
    return ph.analyse(world.config, GROUPS, jobs=1)


def _diff(world: World, parts: list[tuple[str, str]], model: str, k: str) -> float:
    """Seed mean of probe minus B1 over the cells of (dataset, unit) parts, classes a and b
    (every technology and library of the world has fewer than 20 cells of c, or all three)."""
    out = []
    for seed in stage9.SEEDS:
        scores = []
        for m in (model, t9.B1):
            true, pred = [], []
            for dataset, unit in parts:
                cells = sorted(b for b, w in world.segments[dataset].items() if w.unit == unit)
                true += [world.truth[dataset][b] for b in cells]
                pred += [world.predictions[(dataset, m, k, seed)][b] for b in cells]
            classes = [c for c in "abc" if true.count(c) >= MIN_CELLS * len(parts)]
            scores.append(float(sk.f1_score(true, pred, labels=classes, average="macro")))
        out.append(scores[0] - scores[1])
    return float(np.mean(out))


def _row(table: pd.DataFrame, view: str, model: str, k: str) -> pd.Series:
    hit = table[(table["view"] == view) & (table["model"] == model) & (table["k"] == k)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_differences_match_scikit_learn_per_technology_fold_and_library(
    world: World, result: tuple[pd.DataFrame, t9.Rows]
) -> None:
    table, _ = result
    folds = [f"d1-donor-f{f}" for f in t9.FOLDS]
    stacked = _row(table, f"{t9.D1_TECH}/fluidigmc1", "uce-probe", "25")
    assert stacked["diff"] == pytest.approx(
        _diff(world, [(d, "fluidigmc1") for d in folds], "uce-probe", "25")
    )
    assert stacked["level"] == ph.STACKED
    assert stacked["n_classes"] == 2  # c has 15 cells in a technology: the 20-cell rule
    assert stacked["diff_low"] < stacked["diff"] < stacked["diff_high"] < 0
    per_fold = _row(table, ph.fold_tech_view(3, "celseq2"), "tf-probe", "full")
    assert per_fold["diff"] == pytest.approx(
        _diff(world, [("d1-donor-f3", "celseq2")], "tf-probe", "full")
    )
    assert (per_fold["level"], per_fold["fold"], per_fold["n_cells"]) == (ph.FOLD, 3, 60)
    assert per_fold["diff_low"] > 0
    library = _row(table, "d4-pbmc/library/pbmc2-seqwell", "scgpt-probe", "5")
    assert library["diff"] == pytest.approx(
        _diff(world, [("d4-pbmc", "pbmc2-seqwell")], "scgpt-probe", "5")
    )
    assert library["probe"] - library["b1"] == pytest.approx(library["diff"])


def test_the_table_covers_every_technology_probe_and_budget_once(
    result: tuple[pd.DataFrame, t9.Rows],
) -> None:
    table, _ = result
    # 4 technologies stacked and in 4 folds, 6 test libraries; 4 probes; 6 budgets.
    assert len(table) == (4 + 16 + 6) * 4 * 6
    assert not table.duplicated(["view", "model", "k"]).any()
    assert set(table["model"]) == set(t9.PROBES)
    assert np.isfinite(table[["diff", "diff_low", "diff_high"]].to_numpy()).all()
    libraries = table[table["level"] == ph.LIBRARY].drop_duplicates("view")
    by_library = libraries.set_index(libraries["sample"] + "-" + libraries["technology"])
    assert by_library.loc["pbmc1-seqwell", "test_group"] == "tech"
    assert by_library.loc["pbmc2-10x-v2", "test_group"] == "donor"
    assert by_library.loc["pbmc2-dropseq", "test_group"] == "both"
    groups = table.drop_duplicates("technology").set_index("technology")["group"].to_dict()
    assert groups["celseq2"] == "plate"
    assert groups["dropseq"] == "droplet"
    # Technologies outside MJ's grouping are not assigned to a group.
    assert {groups[t] for t in ("celseq", "fluidigmc1", "indrops", "10x-v2")} == {ph.NOT_GROUPED}


def test_post_hoc_output_has_intervals_and_no_p_value_or_decision(
    result: tuple[pd.DataFrame, t9.Rows],
) -> None:
    table, _ = result
    for column in table.columns:
        assert not column.endswith("_p")
        assert "holm" not in column
        assert "decision" not in column


def test_rows_are_those_of_the_stage_9_analysis(
    world: World, result: tuple[pd.DataFrame, t9.Rows]
) -> None:
    _, rows = result
    tables, _ = stage9.analyse(world.config, jobs=1, check_summary=False)
    check = ph.check_rows(rows, tables["rows"])
    # Stacked technologies and libraries: B1 and four probes at six budgets.
    assert check == {"rows_compared": (4 + 6) * 5 * 6, "largest_difference": 0.0}
    moved = tables["rows"].assign(macro_f1_high=tables["rows"]["macro_f1_high"] + 1e-3)
    with pytest.raises(ValueError, match="differ from the Stage 9 analysis"):
        ph.check_rows(rows, moved)


def test_seed_means_are_checked_against_the_summarys_group_rows(
    world: World, result: tuple[pd.DataFrame, t9.Rows]
) -> None:
    table, _ = result
    datasets = (*stage9.FOLD_DATASETS, stage9.D4_DATASET)
    specs = [
        GroupScoreSpec(dataset=d, split="ood", column=BATCH_COL, min_test_cells_per_class=20)
        for d in datasets
    ]
    config = scoring_config(world.config.runs_dir, groups=specs)
    part = table[(table["model"] == "uce-probe") & (table["k"] == "10")]
    scored = [
        row
        for dataset in datasets
        for model in (t9.B1, "uce-probe")
        for seed in stage9.SEEDS
        for row in score.score_run(world.run_dirs[(dataset, model, "10", seed)], config)
    ]
    summary = to_frame(scored)
    check = ph.check_summary(part, summary)
    assert check["values_compared"] == (16 + 6) * 2
    assert check["largest_difference"] < 1e-12
    with pytest.raises(ValueError, match="differ from the summary"):
        ph.check_summary(part.assign(b1=part["b1"] + 1e-3), summary)
    with pytest.raises(ValueError, match="no summary row"):
        ph.check_summary(table[table["k"] == "full"], summary)


def test_the_committed_grouping_is_the_one_mj_gave() -> None:
    config = ph.load_config(Path("configs/stage9_posthoc.yaml"))
    assert config.analysis == Path("configs/stage9_analysis.yaml")
    assert config.groups == {
        "celseq2": "plate",
        "smartseq2": "plate",
        "10x-v3": "droplet",
        "dropseq": "droplet",
        "indrops": "droplet",
        "seqwell": "droplet",
    }


# ---- the embedding cost table ---------------------------------------------------------


def test_embedding_cost_is_read_from_the_step_seal_and_pipeline_records(tmp_path: Path) -> None:
    seals, log = write_pod_records(tmp_path, shared=True)
    table = embedding_cost.collect(tmp_path, seals, log, hourly_usd=0.5).set_index("model")
    uce = table.loc["UCE"]
    assert (uce["cells"], uce["dim"]) == (1000, 8)
    assert uce["embed_seconds"] == 500.0  # two steps of one cache add up
    assert uce["cells_per_second"] == pytest.approx(2.0)
    # The pipeline step that holds the seal time, not the relaunch that embedded nothing.
    assert uce["step_seconds"] == 600.0
    assert uce["usd"] == pytest.approx(600 / 3600 * 0.5)
    assert bool(uce["shared_pod"]) is True  # a head grid overlapped this step
    assert bool(table.loc["TranscriptFormer", "shared_pod"]) is False


def test_embedding_cost_refuses_to_fill_a_gap(tmp_path: Path) -> None:
    seals, log = write_pod_records(tmp_path)
    steps = tmp_path / "results/cache/uce_emb/abc/steps.jsonl"
    kept = steps.read_text().splitlines()[0]
    steps.write_text(kept + "\n")
    with pytest.raises(ValueError, match="the time of the rest is not recorded"):
        embedding_cost.collect(tmp_path, seals, log, 0.5)
    steps.unlink()
    with pytest.raises(ValueError, match="embedding time is not recorded"):
        embedding_cost.collect(tmp_path, seals, log, 0.5)
    with pytest.raises(ValueError, match="no pipeline log"):
        embedding_cost.collect(tmp_path, seals, tmp_path / "absent.log", 0.5)
    (seals / "uce__d1-pancreas.json").unlink()
    with pytest.raises(ValueError, match="no seal file of uce"):
        embedding_cost.collect(tmp_path, seals, log, 0.5)
