# Project 2 (start after the agent project ships): Do single-cell foundation models beat simple baselines?

Working repo name: `scfm-bench`
Owner: MJ Ghasemi
Plan version: v2, 2026-11-29 (adds the pilot gate, cut lines, and the article deliverable)

---

## 0. How to use this file with Claude CLI

1. Create an empty repo `scfm-bench`, save this file as `docs/PLAN.md`.
2. Copy section 12 into `CLAUDE.md` at the repo root.
3. In each session say: `Read docs/PLAN.md. Do Stage N only. Stop when its acceptance criteria pass and show me the evidence.`
4. One stage per session. One commit (or PR) per stage. Do not start Stage N+1 in the same session.

Things marked **VERIFY** were not confirmed when this plan was written (download URLs, package versions, model checkpoints). Claude CLI must confirm them from the official source in the stage where they appear, and record what it found in `docs/DECISIONS.md`. Never guess a URL or a version.

---

## 1. The question

> On cell-type annotation, when the test cells come from a donor or a sequencing technology the model has never seen, do pretrained single-cell foundation models beat simple baselines trained from scratch? At what labelled-data budget, and at what compute cost?

This is a replication-plus-extension, and the README must say so. Prior work disagrees:

- Boiarsky et al. 2023 found L1 logistic regression competitive with scBERT and scGPT on annotation, including few-shot. https://www.biorxiv.org/content/10.1101/2023.10.19.563100
- Kedzierska et al. 2025 (Genome Biology) found scGPT and Geneformer unreliable zero-shot, often behind simpler methods. https://link.springer.com/article/10.1186/s13059-025-03574-x
- Other evaluations report foundation models clearly ahead of logistic regression on some datasets (for example the multiple sclerosis set). 

What this project adds: one harness, identical out-of-distribution splits for every model, label-efficiency curves, confidence intervals, and a cost column. The deliverable is the evaluation, not a new model.

### Hypotheses (write these in the README before running anything)

- H1: With full training labels, logistic regression on highly variable genes is within 2 macro-F1 points of the best foundation model on at least 2 of 3 datasets.
- H2: Foundation models gain their largest advantage in the few-shot regime (25 or fewer labelled cells per class).
- H3: The gap between in-distribution and out-of-distribution macro-F1 is not smaller for foundation models than for baselines.

Either outcome is a result. Do not tune until a hypothesis "wins".

---

## 2. Scope

In scope:
- Task: supervised cell-type annotation (multi-class classification per cell).
- 3 datasets, 2 split types, 4 training regimes, 5 seeds.
- 5 baselines, 2 foundation models (a third is a stretch goal).

Out of scope (do not build):
- Perturbation prediction, batch integration metrics, gene network inference.
- Pretraining any model.
- A web app or dashboard.

---

## 3. Datasets

All three are public human scRNA-seq datasets with author cell-type labels and a donor or batch column. Raw counts are required (Geneformer and scVI need raw counts; scGPT needs gene symbols; Geneformer needs Ensembl IDs). If a source only offers normalized data, reject it and pick another.

| ID | Dataset | Why | OOD axis | Source (VERIFY in Stage 1) |
|---|---|---|---|---|
| D1 | Human pancreas, multi-technology | Standard annotation benchmark; strong technology batch effects | held-out technology | scIB benchmark data release (Luecken et al. 2022) |
| D2 | Human immune / PBMC, multi-donor | Many donors, fine-grained immune types | held-out donor | scIB "Immune human" release, or a CELLxGENE PBMC collection |
| D3 | Multiple sclerosis brain (Schirmer et al.) | Used in the scGPT paper; hard, disease shift | held-out condition/donor | scGPT repo data links |

Rules:
- If any source fails verification, replace it with a CELLxGENE Census dataset that has raw counts, at least 6 donors, and at least 8 cell types, and record the swap in `docs/DECISIONS.md`.
- Subsample to at most 100k cells per dataset (stratified by cell type and donor) to keep GPU cost bounded.
- Drop cell types with fewer than 50 cells in total. Record what was dropped.
- Store a `data/manifest.json` with source URL, download date, file hash, cell and gene counts.

Pretraining overlap caveat: foundation models may have seen these datasets during pretraining. Check each model's pretraining corpus description and report overlap per dataset in the README. This biases results in favour of the foundation models, which makes a baseline win more convincing and a foundation-model win less so. Say that.

---

## 4. Splits

For each dataset produce two split files (cell barcodes only, committed to the repo):

- `iid`: random 70/10/20 stratified by cell type.
- `ood`: hold out whole groups. D1: one or two technologies as test. D2: 20-25% of donors as test. D3: a set of donors as test (prefer the split used in the scGPT paper if it can be reproduced). Validation is a held-out group from the training side.

Few-shot subsets are drawn from the `ood` training split: k in {5, 10, 25, 50, 100} labelled cells per class, 5 seeds each, nested (the k=5 set is inside the k=10 set).

Leakage rules, enforced by unit tests:
- No barcode appears in more than one of train/val/test.
- No OOD group appears on both sides.
- HVG selection, scaling, PCA, and scVI training use training cells only.
- Label set of test is a subset of the label set of train (cell types absent from train are removed from test and counted).

---

## 5. Models

### Baselines (CPU, runs on the Mac)

| ID | Model | Input |
|---|---|---|
| B0 | Majority class | - |
| B1 | Logistic regression, L1 and L2 (pick by val) | log1p CP10k, top 2000 HVGs |
| B2 | PCA(50) + kNN | same |
| B3 | MLP (2 hidden layers) | same |
| B4 | XGBoost or LightGBM | same |
| B5 | scVI latent (trained on train split) + logistic regression | raw counts |

### Foundation models (GPU)

| ID | Model | Checkpoint (VERIFY in Stage 5/6) |
|---|---|---|
| F1 | scGPT | whole-human checkpoint from the official repo |
| F2 | Geneformer | current default checkpoint on the official Hugging Face repo |
| F3 (stretch) | scFoundation or UCE | official release |

### Regimes

| Regime | Applies to | What happens |
|---|---|---|
| R1 zero-shot + kNN | F1, F2 (B2, B5 as reference) | frozen embeddings, kNN on train labels |
| R2 linear probe | F1, F2 | frozen embeddings, logistic regression head |
| R3 full fine-tune | F1, F2 | official fine-tuning recipe for annotation |
| R4 few-shot | all | R2 and R3 at each k; baselines trained on the same k cells |

Fairness rules:
- Same split files and same label set for every model.
- Hyperparameter budget is fixed and equal in spirit: baselines get a small grid selected on val; foundation models use the authors' recommended settings plus at most 3 learning rates selected on val. The budget is written in `configs/` before runs start.
- Test set is touched once per (model, dataset, split, regime, seed). No test-set peeking; enforce by writing predictions to disk and scoring in a separate step.

---

## 6. Metrics and statistics

- Primary: macro-F1 on the OOD test split.
- Secondary: accuracy, balanced accuracy, per-class F1, expected calibration error.
- Robustness gap: iid macro-F1 minus ood macro-F1.
- Cost: GPU-hours and wall-clock for training and for embedding 10k cells; peak GPU memory; dollars at the rented hourly rate.
- Uncertainty: 5 seeds; report mean and std; 95% bootstrap CI over test cells (1000 resamples); paired bootstrap for "A beats B" claims. A claim of "beats" needs a CI on the difference that excludes zero.

---

## 7. Repository layout

```
scfm-bench/
  CLAUDE.md                 # kept locally, not in the repository (rules: section 12)
  README.md
  pyproject.toml            # uv-managed
  Makefile                  # make data | splits | baselines | fm | score | report
  configs/
    datasets/*.yaml
    models/*.yaml
    experiment.yaml         # the full grid
  src/scfm_bench/
    data/      download.py, preprocess.py, manifest.py
    splits/    make_splits.py, fewshot.py
    models/    base.py (fit/predict/embed interface), lr.py, knn.py, mlp.py, gbm.py, scvi_lr.py, scgpt.py, geneformer.py
    eval/      metrics.py, bootstrap.py, score.py
    runner.py  # one run = (dataset, split, model, regime, k, seed) -> predictions parquet + run.json
    report/    tables.py, figures.py
  tests/
  results/
    runs/<run_id>/{predictions.parquet, run.json}
    summary.parquet
  docs/
    PLAN.md, DECISIONS.md, REPORT.md
  .github/workflows/ci.yml
```

Engineering requirements:
- Every run is one CLI call: `python -m scfm_bench.runner --config ... --seed ...` and is resumable (skip if `run.json` exists and is complete).
- `run.json` records git SHA, config hash, package versions, hardware, timings.
- Foundation models live in separate optional dependency groups (`uv sync --extra scgpt`), because their pinned dependencies conflict. If they cannot coexist, use one environment per model and record this.
- CI runs lint (ruff), type check (pyright or mypy), and unit tests on a 500-cell synthetic fixture. CI never downloads real data.
- Every number in the README comes from `results/summary.parquet` through `report/tables.py`. No hand-typed numbers.

---

## 8. Compute and budget

Assumptions (change here if wrong):
- Development and all baselines on the Mac.
- Foundation-model stages on one rented 24 GB GPU (any provider).
- Estimated GPU time: 40 to 80 hours in total. This is an estimate; measure in Stage 5 on one dataset and re-forecast before running the full grid.

Cost control: run the full pipeline on D1 only first (the "pilot"), then decide whether to cut seeds or k values before D2 and D3.

### Pilot gate (end of Stage 5)

After scGPT runs on D1, stop and write a one-page `docs/PILOT.md` with: measured GPU-hours per run, the forecast for the full grid, and the D1 result so far. MJ decides between the full grid and the minimum version in section 13 before any more GPU is spent. Claude CLI does not continue past this gate without that decision.

---

## 9. Stages

Estimated effort assumes about 8 to 10 hours per week. Total: about 5 weeks.

### Stage 0 - Scaffold (0.5 week)
Tasks: repo layout, uv project, ruff, tests, CI, Makefile stubs, `CLAUDE.md`, `DECISIONS.md`, model interface in `models/base.py`, synthetic fixture.
Acceptance:
- `make test` passes locally and in CI.
- A dummy model runs end to end on the synthetic fixture and writes `predictions.parquet` and `run.json`.

### Stage 1 - Data (1 week)
Tasks: VERIFY the three sources; download scripts; preprocessing to a common AnnData schema (`obs`: cell_type, donor, batch/technology; `var`: gene symbol and Ensembl ID; `layers["counts"]` raw); label harmonization notes; manifest.
Acceptance:
- `make data` reproduces all three datasets from scratch.
- `data/manifest.json` complete; a data card per dataset in `docs/`.
- Tests: raw counts are non-negative integers; no duplicated barcodes; gene ID mapping coverage reported.

### Stage 2 - Splits (0.5 week)
Tasks: iid and ood splits, nested few-shot subsets, leakage tests, a split summary table (cells and classes per side).
Acceptance:
- Split files committed; all leakage tests pass.
- `docs/splits.md` shows class balance per split and which groups are held out.

### Stage 3 - Scoring harness (0.5 week)
Tasks: metrics, bootstrap, paired bootstrap, `score.py` that reads predictions only, summary builder.
Acceptance:
- Metrics unit-tested against scikit-learn on fixed inputs.
- Bootstrap CI test on a synthetic case with known answer.
- B0 majority-class run scored end to end on all datasets.

### Stage 4 - Baselines (1 week)
Tasks: B1 to B5 on all datasets, both splits, full-data and few-shot, 5 seeds.
Acceptance:
- `results/summary.parquet` holds all baseline rows.
- A baseline results table is generated by `report/tables.py`.
- Sanity checks pass: every baseline beats B0; iid score is not below ood score by more than noise.

### Stage 5 - scGPT (1 week)
Tasks: VERIFY checkpoint and install; embedding extraction; R1, R2, R3 on the D1 pilot; measure GPU cost; re-forecast; then D2, D3 and few-shot.
Acceptance:
- Reproduction check: on a dataset the scGPT authors report, the fine-tuned score is within a few points of the published number, or the gap is explained in `DECISIONS.md`.
- Cost numbers recorded in `run.json`.

### Stage 6 - Geneformer (1 week)
Same as Stage 5 for Geneformer (tokenization from raw counts with Ensembl IDs). Same acceptance criteria.

### Stage 7 - Analysis (0.5 week)
Tasks: final tables and figures:
1. Main table: macro-F1 (OOD) per model per dataset with CI.
2. Label-efficiency curves: macro-F1 vs k, one panel per dataset.
3. Robustness gap bar chart.
4. Cost vs quality scatter.
5. Per-class analysis: which cell types foundation models win or lose on (rare vs common).
Acceptance:
- Each hypothesis H1 to H3 gets a written verdict backed by a paired-bootstrap result.
- `make report` regenerates every table and figure from `results/`.

### Stage 8 - Write-up and release (0.5 week)
Tasks: README (see section 10), `docs/REPORT.md` (3 to 5 pages), article draft and website card (section 14), limitations, reproduction instructions, tag v1.0.
Acceptance:
- A fresh clone plus `make data splits baselines score report` reproduces the baseline table on CPU.
- README reviewed against the checklist in section 10.
- `docs/ARTICLE.md` exists and every number in it matches `results/summary.parquet`.

---

## 10. README checklist

1. One-paragraph answer to the question, with the main number.
2. Main results table and the label-efficiency figure.
3. What was held equal across models (splits, budget, test access).
4. Pretraining-overlap caveat.
5. Limitations: 3 datasets, one task, subsampling, checkpoints used.
6. How to reproduce; hardware and cost.
7. Related work (the papers in section 1) and how this differs.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Foundation-model installs conflict or break | Separate environments per model; pin versions; record in DECISIONS |
| Cannot reproduce published numbers | Report the gap openly and document the recipe differences |
| GPU cost overrun | D1 pilot and re-forecast before the full grid |
| Dataset source unavailable | Swap to CELLxGENE Census per section 3 rules |
| Result is "it depends" | That is acceptable; report per-regime winners |

---

## 12. CLAUDE.md content (copy to repo root)

```
# scfm-bench

Benchmark of single-cell foundation models vs simple baselines on cell-type annotation.
The full plan is docs/PLAN.md. Follow it stage by stage.

Rules
- Work on one stage per session. Stop at the acceptance criteria and show evidence (test output, file listings, table).
- Never invent a URL, checkpoint name, package version, or result. Items marked VERIFY must be confirmed from the official source and logged in docs/DECISIONS.md.
- Never write a number into README or docs by hand. Numbers come from results/summary.parquet via report/tables.py.
- Test data is scored only by eval/score.py from saved predictions. Do not use test labels anywhere else.
- Fit preprocessing (HVGs, scaling, PCA, scVI) on training cells only.
- If a run fails or a result looks wrong, say so. Do not silently change the config, drop a dataset, or reduce seeds. Ask first.
- Use uv, ruff, pytest. Type hints on public functions. Small modules.
- Commit at the end of each stage with message "Stage N: <summary>".
- Large data stays out of git (data/ is gitignored except manifest.json and split files).
- Stop at the pilot gate after Stage 5 on D1 and wait for MJ's decision.
```

---

## 13. Minimum publishable version and cut lines

If time or GPU budget runs short, ship this and nothing less:

- Datasets D1 and D2.
- Baselines B0, B1, B2, B5.
- scGPT only, regimes R2 (linear probe) and R3 (fine-tune).
- Few-shot at k in {10, 50} plus full data.
- 3 seeds.
- OOD and iid splits, bootstrap CIs, cost column.
- Verdicts on H1 and H2.

Cut in this order when behind schedule: F3, then D3, then Geneformer fine-tuning (keep its linear probe), then B4, then calibration error, then k values other than 10 and 50, then seeds 4 and 5. Never cut: the OOD split, the logistic regression baseline, confidence intervals, the leakage tests, the pretraining-overlap caveat.

Two foundation models on two datasets with honest statistics is a finding. Three models with one seed and no intervals is not.

---

## 14. Article and website card

Article (`docs/ARTICLE.md`, 1,200 to 1,800 words, Medium or the personal site blog):
1. The question, and the two prior papers that disagree.
2. What was held equal: splits, tuning budget, test access.
3. Three findings, one per hypothesis, each with one figure (main table, label-efficiency curve, robustness gap).
4. Cost: what each point of macro-F1 cost in GPU-hours.
5. Limitations, stated plainly, including pretraining overlap.

Title pattern: state the finding. For example "Logistic regression matched scGPT on unseen donors, until labels dropped below N per class". Fill from results; if foundation models win clearly, the title says that.

Website card (Projects section), filled from results only:
```
Title:    <the finding in under 12 words>
Summary:  One sentence: models compared, datasets, the held-out condition.
Numbers:  best baseline macro-F1 | best foundation model macro-F1 | GPU-hours ratio
Links:    Article | Code
```
