# scfm-bench

**Status: Stage 6 (Geneformer, frozen embeddings only) is complete on D1, D2 and D3.
The analysis (Stage 7) has not been done.** The three datasets build from their public
sources and their splits are frozen. The baselines B0 to B5, scGPT (frozen kNN, linear
probe, and two fine-tuning protocols) and Geneformer (frozen kNN and linear probe; its
fine-tuning was cut) have run, and their saved predictions are scored into
`results/summary.parquet`. Geneformer rows are marked in every table where its
pretraining corpus contains the dataset's source studies (see Geneformer limitations). Which runs exist is whatever
`make score` prints. No verdict on the hypotheses is drawn before Stage 7; the scGPT
pilot readout is in [docs/PILOT.md](docs/PILOT.md).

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
make splits     # write the split files (only if absent) and docs/splits.md, then check them
make majority   # majority-class baseline on the three datasets, both splits
make baselines  # B0, then B1 to B5 over configs/experiment.yaml (DATASET=d1-pancreas for one)
make score      # score every saved run into results/summary.parquet and print the tables
make sanity     # exit 1 if a baseline fails a sanity check
make setup-scgpt  # the separate scGPT environment (envs/scgpt); needs a CUDA GPU
make fm           # scGPT R1, R2, R3 over the grids (DATASET=..., JOBS=n)
make fm-default   # scgpt-ft-default, the post-pilot fine-tuning protocol
make pilot        # regenerate docs/PILOT.md
make setup-geneformer  # the separate Geneformer environment (envs/geneformer); needs a CUDA GPU
make fm-geneformer     # Geneformer R1 (kNN) and R2 (linear probe) over the grids (DATASET=...)
```

`make smoke` writes `results/smoke/<run_id>/predictions.parquet` and `run.json`.
`make data` downloads about 3.4 GB into `data/raw/`, writes `data/processed/*.h5ad`,
`data/manifest.json` and the data cards, and skips anything already built
(`make data FORCE=1` rebuilds). The split files under `data/splits/` are committed and
frozen: `make splits` fails if a build would change them. The target `report` is a stub
that fails until Stage 7 implements it.

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`. `make setup` installs
the `scvi` extra (scvi-tools and PyTorch) for baseline B5; `make setup EXTRAS=` skips it.

## Baselines

| ID | Model | Input |
|---|---|---|
| B0 | Majority class (full data only) | none |
| B1 | Logistic regression, L1 or L2 | log1p CP10k, top 2000 highly variable genes, scaled |
| B2 | PCA(50) + kNN | same |
| B3 | MLP, two hidden layers | same |
| B4 | LightGBM | same, unscaled |
| B5 | scVI latent + logistic regression | raw counts of the top 2000 highly variable genes |

- Each model has a small hyperparameter grid in `configs/models/`, committed before any
  run and selected on validation macro-F1 only. Training length is fixed; nothing is
  stopped early.
- Gene selection, scaling, PCA and scVI are fitted on training cells only (tested).
- Few-shot runs get k labelled cells per class and no validation labels; their
  hyperparameters are the ones selected by the full-data run of the same seed.
- In few-shot runs B5 trains scVI on all training cells without labels and its classifier
  on the k labelled cells. It is marked semi-supervised in the tables; B1 to B4 see only
  the k cells.
- B5 uses no batch covariate (the OOD test batches do not occur in training, so scVI does
  no batch correction here) and the top 2000 highly variable genes, not every gene.
- B1, B3 and B4 also choose between unweighted and class-balanced training on validation
  macro-F1. That option was added after the first D1 test scores were seen
  (`docs/DECISIONS.md`); the scores before it are in `results/archive/`.
- B1's L1 fits (saga) stop at a cap of 500 iterations. The cap was 200 in the first runs
  and was raised by a rule written down before a probe on training and validation cells:
  fits at 500 have not converged by the solver's tolerance, but in the probe each is
  within 0.005 of the validation macro-F1 of its converged fit. The 200 cap had been
  acting as extra regularisation that raised L1 validation scores. This change was made
  after test scores were seen; the B1 scores before it are in `results/archive/`
  (`docs/DECISIONS.md`, B1 saga cap).
- `make baselines` runs one process per run, skips complete runs, and needs a clean git
  tree. `make baselines JOBS=8` runs eight at a time; timings from such runs are marked
  contended in the tables and are not a cost measurement.

## Scoring

Models never score themselves. A run saves its predictions, and `make score` reads the
saved predictions of every run under `results/runs/` and rebuilds
`results/summary.parquet`, which is committed and is the only source of reported numbers
(`python -m scfm_bench.report.tables --summary results/summary.parquet` prints them).

- **Macro-F1 is averaged over the classes that have test cells.** Predicting a class that
  is absent from the test set still counts as an error on the true class.
- **Confidence intervals** are percentile bootstrap intervals over test cells; the
  settings are in `configs/scoring.yaml`. "A beats B" needs a paired bootstrap interval on
  the difference that excludes zero (`eval/score.py`, `compare_runs`).
- **D1** is scored on the pooled test set. Per-technology scores are secondary and average
  only over the classes with enough test cells in that technology (threshold in
  `configs/scoring.yaml`).
- **Robustness gap** (IID minus OOD macro-F1) compares matching classes: the IID macro-F1
  is averaged over the classes scored in the same dataset's OOD test set, and the tables
  show how many classes that is.
- A run made from a git tree with uncommitted changes is refused by `make score`.

## Data

| ID | Dataset | Out-of-distribution axis | Data card |
|---|---|---|---|
| D1 | Human pancreas across sequencing technologies (scIB) | technology | [docs/data_card_d1-pancreas.md](docs/data_card_d1-pancreas.md) |
| D2 | Human immune cells, bone marrow and PBMC (scIB) | study | [docs/data_card_d2-immune.md](docs/data_card_d2-immune.md) |
| D3 | Multiple sclerosis cortex, Schirmer et al. 2019 (EBI Single Cell Expression Atlas) | donor and disease | [docs/data_card_d3-ms.md](docs/data_card_d3-ms.md) |

Every number about the data (cells, genes, what was dropped, gene identifier coverage)
is in the data cards, which `make data` generates from `data/manifest.json`.

## Splits

Each dataset has an `iid` split (random, stratified by cell type) and an `ood` split that
holds out whole groups: the non-inDrop technologies for D1, one study for D2, and the
multiple sclerosis donors for D3. Few-shot training subsets are nested and drawn from the
OOD training side. The held-out groups, the cells per class on every side, the classes
removed for having too few training cells, and the alternatives that were considered are
in [docs/splits.md](docs/splits.md), generated by `make splits`.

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

### scGPT limitations

- **The reproduction check compares with the tutorial's saved output, not the paper's
  number.** scGPT was fine-tuned on the authors' copy of the multiple sclerosis dataset
  with their split, and its score is compared with the saved output of the authors'
  annotation tutorial at the pinned scGPT commit. The published paper's own number could
  not be read (docs/DECISIONS.md, Stage 5), so agreement with the paper is not shown.
- **Two fine-tuning protocols, one of them added after the D1 pilot.** `scgpt-ft` is the
  pre-registered protocol (three learning rates and class weighting, selected on
  validation). `scgpt-ft-default` (the tutorial's settings, nothing selected, ten epochs
  at every training size) was added after the D1 pilot results were seen. Both are
  reported in every table, and a claim that a baseline matches or beats scGPT must hold
  against both.

### Geneformer limitations

- **Its pretraining corpus contains source studies of D1 and D3.** Geneformer-V2's
  pretraining corpus (Genecorpus-104M) lists the D1 studies of three of the four OOD test
  technologies and the D3 study, so the model saw those cells, without labels, before this
  benchmark. D2's studies were not found by DOI, but that is not ruled out. Every table
  marks Geneformer rows on D1 and D3 "source studies present in the pretraining corpus
  (unlabelled)" and on D2 "pretraining corpus: not found, not ruled out"
  (`src/scfm_bench/report/overlap.py`). scGPT's corpus had none of the three, so
  comparisons between the two models carry this confound (docs/DECISIONS.md, Stage 6).
- **Its vocabulary is protein-coding genes.** Geneformer covers 85% of D3 counts; the
  per-dataset coverage table is in docs/DECISIONS.md (Stage 6, gene coverage).
- **Input is cut at 4,096 tokens.** 28% of D1 cells are truncated and lose their
  lowest-ranked genes, as in the official recipe (docs/DECISIONS.md, Stage 6, smallest
  runs).
- **Frozen embeddings only.** Geneformer is evaluated with a kNN head and a linear probe;
  fine-tuning was cut (docs/PLAN.md section 13; docs/DECISIONS.md, Stage 6).
- **Each model follows its own official embedding recipe.** Geneformer's kNN uses the raw
  CLS embedding that the official extractor returns; scGPT's kNN uses unit-length
  embeddings, as scGPT's own recipe does. The heads, grids and selection rule are
  otherwise identical.

## Layout

- `docs/PLAN.md`: the full plan, stage by stage.
- `docs/DECISIONS.md`: dated decisions, verified facts, follow-ups.
- `configs/`: dataset, model and run configuration (validated on load).
- `src/scfm_bench/`: the package. `models/base.py` is the interface every model implements.
- `configs/data.yaml`, `configs/datasets/`: sources, hashes and column mapping of each dataset.
- `src/scfm_bench/data/`: download, count policy, gene mapping, preprocessing, manifest, data cards.
- `configs/splits.yaml`, `src/scfm_bench/splits/`: split rules, builders, leakage checks, the split report.
- `configs/runs/`: run configs for the real datasets.
- `data/splits/`: the frozen split files (barcodes only) and their hashes.
- `configs/scoring.yaml`, `src/scfm_bench/eval/`: metrics, bootstrap, the scorer and the summary table.
- `src/scfm_bench/report/tables.py`: tables generated from `results/summary.parquet`.
- `results/summary.parquet`: one row per run and scope; `results/runs/` stays out of git.
- `tests/`: unit and integration tests on small synthetic fixtures; `-m realdata` checks the real datasets.
