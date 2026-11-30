# scfm-bench

**Status: Stage 1 (data). No benchmark results exist yet.** The three datasets build
from their public sources; only a majority-class dummy model on synthetic data runs.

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
make check      # lint, type check, tests (synthetic fixtures, no downloads)
make smoke      # dummy model end to end on the synthetic fixture
make data       # download and preprocess the three datasets, then check them
```

`make smoke` writes `results/runs/<run_id>/predictions.parquet` and `run.json`.
`make data` downloads about 3.4 GB into `data/raw/`, writes `data/processed/*.h5ad`,
`data/manifest.json` and the data cards, and skips anything already built
(`make data FORCE=1` rebuilds). The targets `splits`, `baselines`, `fm`, `score` and
`report` are stubs that fail with the stage that will implement them.

## Data

| ID | Dataset | Out-of-distribution axis | Data card |
|---|---|---|---|
| D1 | Human pancreas across sequencing technologies (scIB) | technology | [docs/data_card_d1-pancreas.md](docs/data_card_d1-pancreas.md) |
| D2 | Human immune cells, bone marrow and PBMC (scIB) | study | [docs/data_card_d2-immune.md](docs/data_card_d2-immune.md) |
| D3 | Multiple sclerosis cortex, Schirmer et al. 2019 (EBI Single Cell Expression Atlas) | donor and disease | [docs/data_card_d3-ms.md](docs/data_card_d3-ms.md) |

Every number about the data (cells, genes, what was dropped, gene identifier coverage)
is in the data cards, which `make data` generates from `data/manifest.json`.

### Data limitations

- **Some counts are rounded estimates, not raw counts.** Batches published in normalized
  units (TPM, RPKM) are dropped. Batches that hold fractional estimates of counts are
  rounded to the nearest integer: CEL-seq, CEL-seq2 and Fluidigm C1 in D1, and all of D3,
  which is the Expression Atlas requantification with Alevin. Each data card reports, per
  batch, the share of non-integer entries, the largest deviation from an integer, and the
  share of entries that rounded to zero. Models that assume raw counts (scVI, Geneformer)
  see these estimates.
- **D1 has no donor column.** Outside inDrop, the finest grouping is the study.
- **D2 mixes bone marrow and PBMC across studies** and keeps only the genes shared by all
  of them, far fewer than a full transcriptome.
- **D3 is not the scGPT paper's copy of the dataset.** That copy is already normalized, so
  the cells and genes used here may differ from it.
- **Gene identifiers are matched exactly against one Ensembl release.** Genes without a
  match are kept but lack either a symbol or an Ensembl ID, so a model that needs the
  missing identifier cannot use them.

## Layout

- `docs/PLAN.md`: the full plan, stage by stage.
- `docs/DECISIONS.md`: dated decisions, verified facts, follow-ups.
- `configs/`: dataset, model and run configuration (validated on load).
- `src/scfm_bench/`: the package. `models/base.py` is the interface every model implements.
- `configs/data.yaml`, `configs/datasets/`: sources, hashes and column mapping of each dataset.
- `src/scfm_bench/data/`: download, count policy, gene mapping, preprocessing, manifest, data cards.
- `tests/`: unit and integration tests on small synthetic fixtures; `-m realdata` checks the real datasets.
