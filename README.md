# scfm-bench

**Status: Stage 0 (scaffold). No benchmark results exist yet.** Only a majority-class
dummy model on synthetic data runs; nothing here says anything about real models.

## The question

On cell-type annotation, when the test cells come from a donor or a sequencing
technology the model has never seen, do pretrained single-cell foundation models
beat simple baselines trained from scratch? At what labelled-data budget, and at
what compute cost?

This is a replication-plus-extension of prior work that disagrees:

- Boiarsky et al. 2023: <https://www.biorxiv.org/content/10.1101/2023.10.19.563100>
- Kedzierska et al. 2025: <https://link.springer.com/article/10.1186/s13059-025-03574-x>

What this project adds: one harness, identical out-of-distribution splits for every
model, label-efficiency curves, confidence intervals, and a cost column.

## Hypotheses (written before any run)

- **H1**: With full training labels, logistic regression on highly variable genes is
  within 2 macro-F1 points of the best foundation model on at least 2 of 3 datasets.
- **H2**: Foundation models gain their largest advantage in the few-shot regime
  (25 or fewer labelled cells per class).
- **H3**: The gap between in-distribution and out-of-distribution macro-F1 is not
  smaller for foundation models than for baselines.

Either outcome is a result.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```
make setup      # create the environment from uv.lock
make check      # lint, type check, tests
make smoke      # dummy model end to end on the synthetic fixture
```

`make smoke` writes `results/runs/<run_id>/predictions.parquet` and `run.json`.
The targets `data`, `splits`, `baselines`, `fm`, `score` and `report` are stubs that
fail with the stage that will implement them.

## Layout

- `docs/PLAN.md`: the full plan, stage by stage.
- `docs/DECISIONS.md`: dated decisions, verified facts, follow-ups.
- `configs/`: dataset, model and run configuration (validated on load).
- `src/scfm_bench/`: the package. `models/base.py` is the interface every model implements.
- `tests/`: unit and integration tests on a 500-cell synthetic fixture.
