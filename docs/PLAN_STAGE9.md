# Stage 9 (extension after v1.0): is it the tissue or the kind of shift?

Plan version: 2, 2026-12-19, with MJ's decisions of that day (`docs/DECISIONS.md`,
"2026-12-19: Stage 9 decisions by MJ"). Written before any Stage 9 data was downloaded,
any model was run or any compute was rented. Sources for every verified fact are in
`docs/DECISIONS.md`, entry "2026-12-19: Stage 9 (plan)". Items marked **VERIFY** are not
confirmed yet and must be confirmed in the sub-stage where they appear.

Cell counts in this file are copied from command output on `data/` or from the sources
named in the decisions entry. They are design inputs, not results. No score is typed here.

---

## 1. The question

v1.0 found that the winner depended on the dataset: logistic regression (B1) was ahead on
D1 (pancreas, unseen technologies) and the foundation models were ahead on D3 (cortex,
unseen patients). Tissue and kind of shift changed together across the three datasets, so
v1.0 could not say which of the two explains the reversal (`docs/REPORT.md`, section 8;
`docs/DECISIONS.md`, 2026-12-10, "Independence limitation and causal wording").

> Stage 9 asks: when tissue is held fixed, does the frozen foundation models' standing
> against logistic regression depend on whether the test cells differ by donor or by
> sequencing technology? And does the v1.0 pattern hold for two newer foundation models
> used as frozen embedders?

The design is two tissues, each with a donor shift and a technology shift measured on the
same fitted models:

| Tissue | Donor shift (same technology) | Technology shift |
|---|---|---|
| Pancreas | D1-donor: held-out inDrop donors (new) | the four other D1 technologies, scored on the same fitted models (new runs; same test cells as the v1.0 D1 OOD test set) |
| Blood (PBMC) | D4, PBMC2 10x v2 (new) | D4, the other PBMC1 technologies, same sample as training (new) |

What Stage 9 still cannot do: it has two tissues, four pancreas donors and two PBMC
samples. A consistent result across the two tissues is evidence about these datasets, not
a general law. D3 (cortex, disease shift) has no technology-shift counterpart and stays
outside the 2 x 2.

---

## 2. Scope

In scope:
- Two new test designs: D1-donor and D4.
- Two new foundation models as frozen embedders (section 5), with kNN (R1) and linear
  probe (R2), on D1, D2, D3 (the v1.0 splits), D1-donor and D4.
- The existing frozen rows (`scgpt-knn`, `scgpt-probe`, `geneformer-knn`,
  `geneformer-probe`) and baselines B0 to B5 on D1-donor and D4 (B3, B4 and B5 added by
  MJ's decision; CPU only).
- One exploratory arm: fine-tuned scGPT (`scgpt-ft`, the v1.0 settings) at full data on
  D1-donor and D4 (section 6, block E).

Out of scope (do not build):
- Fine-tuning of any model other than the exploratory scGPT arm; few-shot fine-tuning;
  `scgpt-ft-default`.
- New hypotheses about H1 to H3. The v1.0 verdicts stand as published.
- Any change to the v1.0 splits, runs, summary rows or documents, other than a new,
  clearly marked Stage 9 section in the README once results exist.

Rules carried over unchanged: every rule of `docs/PLAN.md` section 12; the count policy;
the 10-training-cell rule; few-shot runs get no validation labels and take the full-data
run's hyperparameters; one official recipe per model; selection on validation macro-F1
only; test labels are read only by `eval/` from saved predictions.

---

## 3. New test sets

### 3a. D1-donor (pancreas, inDrop only)

**What `data/` holds** (counted from `data/processed/d1-pancreas.h5ad`, `obs` only): the
inDrop study has 4 donors and 8,506 cells in the 10 cell types of the processed file.

| cell type | inDrop1 | inDrop2 | inDrop3 | inDrop4 | all |
|---|---:|---:|---:|---:|---:|
| acinar | 110 | 3 | 843 | 2 | 958 |
| activated_stellate | 51 | 81 | 100 | 52 | 284 |
| alpha | 236 | 676 | 1130 | 284 | 2326 |
| beta | 872 | 371 | 787 | 495 | 2525 |
| delta | 214 | 125 | 161 | 101 | 601 |
| ductal | 120 | 301 | 376 | 280 | 1077 |
| endothelial | 130 | 23 | 92 | 7 | 252 |
| gamma | 70 | 86 | 36 | 63 | 255 |
| macrophage | 14 | 17 | 14 | 10 | 55 |
| quiescent_stellate | 92 | 22 | 54 | 5 | 173 |
| **all cells** | 1909 | 1705 | 3593 | 1299 | 8506 |

**Proposed split: leave one donor out, four folds.** In fold f one donor is the test
donor, the next donor in name order (wrapping around) is validation, and the other two are
training. The validation donor is fixed by this rule, not chosen from scores.

| fold | test donor | validation donor | training donors | train cells | val cells | test cells | smallest training class |
|---|---|---|---|---:|---:|---:|---|
| f1 | inDrop1 | inDrop2 | inDrop3, inDrop4 | 4892 | 1705 | 1909 | macrophage, 24 |
| f2 | inDrop2 | inDrop3 | inDrop1, inDrop4 | 3208 | 3593 | 1705 | macrophage, 24 |
| f3 | inDrop3 | inDrop4 | inDrop1, inDrop2 | 3614 | 1299 | 3593 | macrophage, 31 |
| f4 | inDrop4 | inDrop1 | inDrop2, inDrop3 | 5298 | 1909 | 1299 | macrophage, 31 |

- Every class has at least 10 training cells in every fold, so the 10-training-cell rule
  removes nothing.
- **Each fold has two test groups, scored on the same fitted model:** `donor` (the
  held-out inDrop donor) and `tech` (the 6,278 cells of the four other technologies, the
  v1.0 D1 OOD test cells). Training set, hyperparameters and model are identical for the
  two groups, so their difference is the effect of the kind of shift alone.
- **Headline scores.** Donor shift: macro-F1 of the pooled out-of-donor predictions (each
  of the 8,506 inDrop cells is predicted once per seed, by the fold that held its donor
  out), over the 10 classes. Technology shift: macro-F1 over the stacked predictions of
  the four folds on the 6,278 technology test cells. Per-fold and per-technology scores
  are secondary and use only classes with at least 20 test cells (the v1.0 rule); several
  classes fall below 20 in single folds (acinar has 3 cells in inDrop2 and 2 in inDrop4).
- **Few-shot.** k in {5, 10, 25, 50, 100} from each fold's training side, seeds 0 to 4,
  nested, as in v1.0. Macrophage is short of k from k=25 or k=50 on, depending on the
  fold, and three more classes are short at k=100 in some folds; a short class uses all
  its cells (v1.0 rule).
- **Known weaknesses, stated now.** Four donors. Validation donors inDrop2 and inDrop4
  hold 3 and 2 acinar cells, so selection on validation is noisy for that class in folds
  f1 and f3. The v1.0 D1 OOD models were trained on three donors, these on two, so
  Stage 9 technology-shift scores are not the v1.0 D1 OOD scores and are not compared with
  them as if they were.
- **Files.** A new split directory `data/splits/d1-donor/` (frozen like the others) that
  points at the existing processed D1 file. The v1.0 split directories are not touched.
  As built in 9a: one sub-directory per fold (`f1` to `f4`) in the layout of the v1.0
  splits, plus `test_groups.csv`, so the runner reads a fold as it reads any split.

**Alternative, not proposed:** one fixed split (test inDrop1, the v1.0 validation donor).
It gives a single test donor, so nothing could be said about donor-to-donor variation.

### 3b. D4 (PBMC, Ding et al. 2020)

Ding et al., "Systematic comparison of single-cell and single-nucleus RNA-sequencing
methods", Nature Biotechnology 38, 737-746 (2020), DOI 10.1038/s41587-020-0465-8.

**What was verified (sources in the decisions entry):**

- **Design.** Two PBMC experiments run on different days. PBMC1: Smart-seq2, CEL-Seq2,
  10x Chromium v2 (runs A and B), 10x Chromium v3, Drop-seq, Seq-Well, inDrops. PBMC2:
  Smart-seq2, CEL-Seq2, 10x Chromium v2, Drop-seq, Seq-Well, inDrops. Within an
  experiment every method started from aliquots of one sample.
- **Sources.** GEO GSE132044 (no account): one PBMC count matrix, 44,615 cells, cell
  names and gene names only, **no labels**. Broad Single Cell Portal SCP424: the authors'
  labels for a 31,021-cell subset (cells sampled by the authors for a fair comparison),
  raw UMI and raw read count files, and a name-mapping file; **file download needs a
  sign-in**. Not on CELLxGENE.
- **Raw counts.** GEO states UMI count matrices for the 3'-end methods and read count
  matrices for Smart-seq2. So every technology has raw counts under the count policy:
  UMI counts for six, integer read counts for Smart-seq2 (as D1's Smart-seq2 batch). The
  Smart-seq2 TPM files on SCP are not used.
- **Labels.** Nine cell types plus "Unassigned" (46 cells, all PBMC1 Seq-Well). Labels
  were assigned per library by clustering and marker-gene scores; they are not harmonised
  across methods and there is no independent ground truth.
- **Licence.** The GEO record carries no licence field. The SCP terms of service say data
  of a public study is "available for unrestricted public view, redistribution and
  reuse". The repository would redistribute barcodes only, as for D1 to D3.
- **Donors.** No source states the number of donors and there is no per-cell donor field.
  GEO sample records give PBMC1 as male and PBMC2 as female, and the two were sourced
  differently, so they are two donors by inference. Donor, day and sample handling are
  therefore one confounded factor ("experiment").

Labelled cells per library (SCP annotation, authors' subset):

| experiment | method | B | CD14+ mono | CD16+ mono | CD4+ T | cytotoxic T | DC | megakaryocyte | NK | pDC | unassigned | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PBMC1 | 10x v2 A | 288 | 640 | 102 | 550 | 1174 | 55 | 221 | 166 | 26 | 0 | 3222 |
| PBMC1 | 10x v2 B | 388 | 379 | 73 | 908 | 954 | 33 | 212 | 263 | 12 | 0 | 3222 |
| PBMC1 | 10x v3 | 346 | 354 | 98 | 960 | 962 | 38 | 270 | 194 | 0 | 0 | 3222 |
| PBMC1 | CEL-Seq2 | 14 | 20 | 21 | 67 | 103 | 0 | 18 | 10 | 0 | 0 | 253 |
| PBMC1 | Drop-seq | 477 | 232 | 149 | 889 | 1189 | 46 | 27 | 185 | 28 | 0 | 3222 |
| PBMC1 | Seq-Well | 387 | 1132 | 0 | 435 | 1121 | 37 | 38 | 0 | 26 | 46 | 3222 |
| PBMC1 | Smart-seq2 | 22 | 34 | 8 | 58 | 117 | 0 | 14 | 0 | 0 | 0 | 253 |
| PBMC1 | inDrops | 374 | 1006 | 108 | 512 | 1108 | 0 | 104 | 0 | 10 | 0 | 3222 |
| PBMC2 | 10x v2 | 862 | 436 | 50 | 963 | 694 | 76 | 32 | 219 | 30 | 0 | 3362 |
| PBMC2 | CEL-Seq2 | 66 | 11 | 0 | 93 | 71 | 0 | 0 | 32 | 0 | 0 | 273 |
| PBMC2 | Drop-seq | 928 | 125 | 49 | 1172 | 789 | 0 | 0 | 299 | 0 | 0 | 3362 |
| PBMC2 | Seq-Well | 140 | 123 | 0 | 131 | 157 | 0 | 0 | 0 | 0 | 0 | 551 |
| PBMC2 | Smart-seq2 | 57 | 26 | 10 | 54 | 76 | 0 | 0 | 50 | 0 | 0 | 273 |
| PBMC2 | inDrops | 671 | 1032 | 136 | 599 | 556 | 148 | 41 | 147 | 32 | 0 | 3362 |

**Source (decided by MJ, 2026-12-19): SCP424, downloaded by MJ through MJ's own
sign-in.** It is the authors' own release and the only one where labels and counts share
cell names. This is a deviation from "`make data` reproduces every dataset from scratch":
D4 needs one manual, signed-in download, and the README must say so.

Files to download from the Download tab of
`https://singlecell.broadinstitute.org/single_cell/study/SCP424`, with their names
unchanged, into `data/raw/d4-pbmc/` (ignored by git, like all raw data). Hashes are not
published. **Updated in sub-stage 9a (2026-12-20):** for the eight small files the
portal lists the size of the gzip-compressed copy it stores, and the browser decompresses
on download, so the file on disk is larger. The sizes on disk and the SHA-256 values
pinned on first use are in `configs/datasets/d4_pbmc.yaml` and the data card
(`docs/DECISIONS.md`, 2026-12-20).

| File | Bytes (portal listing) | Bytes on disk | Needed for |
|---|---:|---:|---|
| `meta.txt` | 642,280 | 2,912,578 | labels, method, experiment per cell |
| `counts.umi.txt.gz` | 115,274,569 | 115,274,569 | raw UMI counts (six technologies) |
| `cells.umi.new.txt` | 225,844 | 1,415,854 | cell names of the UMI matrix |
| `genes.umi.txt` | 238,677 | 840,938 | gene names of the UMI matrix |
| `counts.read.txt.gz` | 152,983,329 | 152,983,329 | raw read counts (Smart-seq2) |
| `cells.read.new.txt` | 227,736 | 1,426,781 | cell names of the read matrix |
| `genes.read.txt` | 238,677 | 840,938 | gene names of the read matrix |
| `meta.counts.new.txt` | 348,407 | 3,029,831 | experiment and method for every count-matrix cell |
| `map.CPM.names.Count.names.txt` | 347,477 | 3,010,276 | correspondence between these cell names and an older naming |
| `README_PBMC_cell.docx` | 1,217,980 | 1,276,371 | the authors' description of the files (read, not parsed) |

Not to download: the log-normalised matrix, the Smart-seq2 RSEM TPM files, the t-SNE
cluster files, bulk results and GTFs.

How `make data` checks them:
1. **Presence and names.** A missing or renamed file stops the build with the list above
   and the portal address. `make data` never contacts the portal.
2. **Size.** Each file's byte count must equal the value in
   `configs/datasets/d4_pbmc.yaml` (the size on disk; see the update above). If a
   file differs, the build stops and MJ is told; the config is changed only after
   looking at why.
3. **SHA-256, pinned on first use.** The first successful check prints each file's
   SHA-256; those values are committed to the config in sub-stage 9a (as for the EBI and
   Ensembl files in Stage 1). From then on a mismatch is refused, and the hashes go into
   `data/manifest.json` and the data card.
4. **Content checks before anything is built:** the cell and gene name files have as many
   lines as their matrix has columns and rows; every labelled cell of `meta.txt` maps to
   exactly one count-matrix column through the two mapping files; the count policy's
   figures per technology (share of non-integer entries, totals per cell). A technology
   that fails the count policy is dropped and reported, not repaired.

Alternatives, not proposed:
- GEO counts plus labels read from the SCP visualisation API. No account, but there is no
  official name mapping: a trial conversion left 1,038 labelled cells unmatched and
  could not match the 526 Smart-seq2 cells at all.
- The SeuratData package `pbmcsca` (31,021 cells, listed as CC BY 4.0, no account). A
  repackaged copy by a tool maintainer, not the primary source; its contents were not
  inspected.

**Settled in sub-stage 9a (2026-12-20), by opening the files.** Both matrices hold
integers only. For every labelled cell the UMI total and gene count in `meta.txt` equal
those of its `counts.umi` column (`counts.read` for Smart-seq2), so the authors' sampling
chose cells and did not change counts. `meta.txt` has the columns NAME, nGene, nUMI,
percent.mito, Cluster, CellType, Experiment, Method. The `.new` cell-name files already
use the names of `meta.txt`, so every one of the 31,021 labelled cells has exactly one
count column without any conversion; the name map is one-to-one and is checked but not
needed. Gene names are `ENSG..._SYMBOL` with unique Ensembl IDs; the annotation release
is not stated in any file, and the build maps by Ensembl ID against release 107, as for
D3 (coverage in the data card). No technology is dropped. Details and figures:
`docs/DECISIONS.md`, 2026-12-20, and `docs/data_card_d4-pbmc.md`. The paragraph below is
the question as it stood in the plan.

*As planned on 2026-12-19:* VERIFY in sub-stage 9a, by opening the files (the checks above): that `counts.umi` and `counts.read` hold
integer counts for the 31,021 labelled cells (the SCP description says "raw"; whether read
sampling changed them is not stated); the column names of `meta.txt`; that the name
mapping is complete; gene identifiers (`ENSG_symbol` in the GEO gene file; the annotation
release behind the Cell Ranger GRCh38 1.2.0 reference is not stated). If a technology
turns out to hold normalised values, it is dropped under the count policy and MJ is told.

**Proposed split.** Train on one technology in one experiment; test on three groups.

| side | cells | which |
|---|---:|---|
| train | 3222 | PBMC1, 10x v2 run A |
| validation | 3222 | PBMC1, 10x v2 run B (same sample, another day) |
| test group `tech` | 13348 | PBMC1: 10x v3, CEL-Seq2, Drop-seq, Seq-Well, Smart-seq2, inDrops (46 unassigned cells removed) |
| test group `donor` | 3362 | PBMC2, 10x v2 |
| test group `both` | 7821 | PBMC2: CEL-Seq2, Drop-seq, Seq-Well, Smart-seq2, inDrops |

- **Why 10x v2 as the training technology** (decided from the label table only): it is
  the only method with every cell type labelled in both experiments, and PBMC1 has a
  second run of it to serve as validation.
- **What each group isolates.** `tech`: another technology on the same sample. `donor`:
  the same technology on the other experiment (donor, day and handling together).
  `both`: both at once; reported, not part of a prediction.
- All nine classes have at least 26 training cells. Few-shot subsets come from the
  training side; pDC is short from k=50 and dendritic cells at k=100.
- **Scoring.** Headline per group: macro-F1 over the classes with support in that group.
  Per-technology scores are secondary, classes with at least 20 test cells.
- **Known weaknesses, stated now.** (1) Labels are per-library cluster labels. Some types
  are missing from whole libraries (no NK cells in PBMC1 Seq-Well, inDrops or
  Smart-seq2), and the paper attributes part of this to data quality, so some test cells
  probably carry another type's label. This lowers every model's score on those
  libraries; it need not be neutral between models. (2) The `donor` group is one sample
  of one technology. (3) 10x data dominates foundation-model pretraining corpora, so a
  10x training side may favour them. *Amended 2026-12-20:* the exploratory matrix that
  was to show other training technologies is dropped (see below), so this weakness
  stands without that check and is stated as a limitation.
- **Dropped by amendment, 2026-12-20, before any D4 run was made or scored (MJ's
  decision; `docs/DECISIONS.md`, 2026-12-20, "Amendment"):** the pre-specified secondary
  D4 split trained on PBMC1 inDrops, and the exploratory train-technology by
  test-technology matrix. Reason: no validation side exists for a split trained on
  inDrops (PBMC1 has one inDrops library), and D4 is the supporting test, not the primary
  one. D4 has one split, the one in the table above. *As planned on 2026-12-19:*
  "Pre-specified secondary split (the D1 parallel): train on PBMC1 inDrops, same test
  logic. inDrops PBMC1 has no NK or dendritic label, so its label set is smaller; this is
  why it is not the primary."
- Cell types with fewer than 50 cells in total: none. Subsampling to 100,000: not needed.

---

## 4. Statistics

The Stage 7 analysis, unchanged unless stated: the score of a row is the mean over five
seeds of macro-F1; intervals are the two-level percentile bootstrap (seeds and test
cells, seeds paired between rows, all rows on the same resampled cells); 10,000
replicates; 95% intervals; p-values by inverting the interval; Holm at 0.05 within a
family; decisions "FM better", "B1 better" or "no difference shown". Generator seed for
Stage 9: 20261219, with its own streams. Rows whose seeds make identical predictions get
test-cell intervals only and are marked.

Additions, fixed now:

1. **Stacked and pooled test sets (D1-donor).** A resample draws cells; all predictions
   of a drawn cell (one per fold for the `tech` group) stay together.
2. **Shift contrast.** For a foundation-model row M and budget k:
   C(M, k) = [M minus B1 on the technology group] minus [M minus B1 on the donor group],
   with the two groups' cells resampled independently and seeds paired (the machinery of
   the v1.0 robustness-gap comparison). C below zero means technology shift costs the
   foundation model more than it costs B1, relative to donor shift.
3. **Units above the cell, where they exist.**
   - D3 (12 test donors): every new-model comparison is also computed with the donor
     cluster bootstrap of the v1.0 post-hoc analysis, this time pre-specified. If the two
     decisions differ, the donor-level one is reported as the decision.
   - D1-donor (4 donors): a cluster bootstrap over four donors is not reliable and is not
     used for decisions. Each comparison is reported per held-out donor, and a
     confirmatory decision additionally requires the same sign in all four donors. With
     four donors no donor-level test can reach p <= 0.05 (a two-sided sign test has a
     smallest p of 0.125); this is stated wherever the result is.
   - Technology groups (4 technologies in D1, 6 in D4 `tech`): a sensitivity analysis
     resamples whole technologies instead of cells, reported next to the main intervals.
     Approximate with so few units; no decision rests on it.
   - D4 `donor`: one sample. No inference beyond that sample.
4. **Embedding seed (decided by MJ).** UCE samples genes at random. Its embeddings are
   computed once with one fixed sampling seed (0) and reused across run seeds, so run
   seeds vary only the few-shot subset, as for Geneformer.

---

## 5. Models

### 5a. Candidates and recommendation

All four were checked on 2026-12-19 against the authors' repositories, model pages and
papers. "Not stated" means no official figure exists; none of the four has an official
memory or speed figure for an RTX 4090.

| | UCE | TranscriptFormer | CellPLM | scFoundation |
|---|---|---|---|---|
| Paper | Rosen, Roohani et al., Nature 656, 183-191 (2026) | Pearce et al., Science 393, aec8514 (2026) | Wen et al., ICLR 2024 | Hao et al., Nature Methods 21, 1481-1491 (2024) |
| Checkpoint | `33l_8ep_1024t_1280.torch` (33 layers, the paper's model); `4layer_model.torch` is the script default | `tf_sapiens` (human only); also `tf_exemplar`, `tf_metazoa` | `20230926_85M` (README) or `20231027_85M` (tutorial); the two sources disagree | `models.ckpt` (key `cell`) |
| Licence, code / weights | MIT / CC BY 4.0 (per DataCite; the figshare API shows no licence) | MIT / MIT, plus the platform's acceptable-use policy | BSD-2-Clause / none stated | Apache-2.0 / "non-commercial research purposes" only, revocable, non-transferable |
| Download without account or API | yes (figshare, MD5 published) | yes (public S3) | yes (Dropbox folder; no checksum) | landing page opens without login; link has changed repeatedly; no checksum |
| GPU memory, official | batch 25 on an 80 GB GPU for 33 layers; nothing for 24 GB | A100 40 GB recommended; 16 GB works at batch size 1 to 4 | not stated; 48,082 cells in one pass on an A100 40 GB | "We recommend using A100 40G or 80G" |
| Speed, nearest official figure | "less than 5 minutes" for the 10k-cell demo on an A100 80 GB (model not named) | none (a tutorial log shows about 8 batches per second, GPU not named) | 0.85 s for 48,082 cells on an A100 40 GB | hosted API: 0.5 to 1 minute per 1,000 cells |
| Time per 10,000 cells on an RTX 4090 | **not verified; measure** | **not verified; measure** | not verified | not verified |
| Input | raw counts, gene symbols, protein-coding genes only | raw counts, Ensembl IDs, `obs["assay"]` | raw counts, Ensembl IDs | raw counts, 19,264 gene symbols |
| Embedding | 1280, unit length | 2048 | 512 | 3072 |
| Pretraining overlap with D1 to D4 | none of the source studies in the training list (Supplementary Table 16) | Muraro 2016 (D1, CEL-seq2) is in the training table; the others not found | released checkpoints were trained on data the authors will not disclose | Oetjen 2018 (D2), Schirmer 2019 (D3) and four samples of Ding 2020 (D4) are in the training list |

**Recommended: UCE and TranscriptFormer (two models).**

- **UCE** has an open licence and open download, and it is the only candidate whose
  training list contains none of this benchmark's source studies, so it is the cleanest
  new witness. Risks: no 24 GB figure for the 33-layer model, throughput unknown, random
  gene sampling without a seed in the stock script, a `--filter` flag that cannot be
  switched off from the command line, and broken auto-download URLs (direct download
  works).
- **TranscriptFormer (TF-Sapiens)** has MIT code and weights, open download, the authors'
  own statement that it runs on 16 GB at small batch size, and a pinned, maintained
  package. Risks: Muraro 2016 is in its pretraining data, so its D1 CEL-seq2 results
  carry the overlap mark; counts are clipped at 30 by default and the author flags
  Smart-seq as a case where that matters; `obs["assay"]` labels must come from a
  vocabulary file inside the weights archive (**VERIFY**).

**Out, with reasons:**

- **scFoundation.** The weights licence allows non-commercial research use only and is
  revocable; whether a public portfolio benchmark qualifies is a legal judgement that was
  not made here. The authors recommend 40 to 80 GB of GPU memory and the script embeds
  one cell per forward pass. The download link is unstable and has no checksum, and no
  package versions are pinned. Its pretraining list contains D3, the D2 training side and
  part of D4, so three of four datasets would carry an overlap mark. The paper's own
  annotation result uses partial fine-tuning, not frozen embeddings.
- **CellPLM.** The maintainer states that the released checkpoints were trained on other
  data than the paper describes and that the exact data will not be released, so
  pretraining overlap cannot be assessed. Cells attend to each other, so a cell's
  embedding depends on which cells are embedded with it; this conflicts with the
  benchmark's rule that test cells do not influence each other's or the training cells'
  features, and with the embedding cache. No licence is stated for the weights, README
  and tutorial name different current checkpoints, and the last commit is from March 2024.

**A third model is not recommended.** The remaining two candidates each fail on something
this benchmark treats as essential (a licence that permits the use, or a pretraining
corpus that can be checked).

### 5b. Recipes (fixed before any run; each model follows its own official recipe)

- **Heads are the v1.0 heads**, same code path, grids and selection rule as `scgpt-knn`
  and `scgpt-probe`: kNN with 10 neighbours, uniform votes, Euclidean distance; L2
  logistic regression on embeddings standardised with training-cell statistics, six
  candidates. A test pins them to the scGPT heads, as for Geneformer.
- **UCE.** Repository `snap-stanford/UCE` at commit `9c41600`. The 33-layer checkpoint
  (the paper's model), one fixed sampling seed (decided by MJ). **Pre-specified
  fallback:** if the 33-layer model does not fit in 24 GB at the smoke run, the 4-layer
  checkpoint (`4layer_model.torch`) is used for every dataset and every UCE row, and the
  report says so. "Does not fit" means (confirmed by MJ): an out-of-memory error at batch size 1, at
  the official precision and sequence length, on the smoke cells of any dataset (the
  smoke includes each dataset's cells with the most expressed genes). The two
  checkpoints are never mixed, and the choice is made on memory alone, before any score
  exists. A model that fits but is slow is a matter for the cost gate (section 9), not
  for this fallback. Settings as the official script:
  1,024 sampled genes, pad length 1,536, the `X_uce` output as returned (unit length).
  Deviations forced by the benchmark, each tested: the sampling is seeded per cell from
  the fixed embedding seed and the barcode; the script's gene and cell filters are not
  applied, because every cell needs a prediction and a file-dependent gene set would make
  an embedding depend on which cells share the file. A cell with no usable gene is an
  error, not a silent drop.
- **TranscriptFormer.** Package `transcriptformer` 0.6.1 (tag `v0.6.1`, torch 2.5.1),
  checkpoint `tf_sapiens`. Defaults: raw counts, clip at 30, 2,047 genes per cell, the
  mean-pooled `embeddings` output. `obs["assay"]` is filled from each dataset's
  technology with labels taken from the checkpoint's own vocabulary; a technology with no
  matching label gets the model's "unknown". The mapping is written down before any run.
- **Fidelity checks before any benchmark run**, as in Stages 5 and 6: every weight loads;
  on a small set of cells the adapter's embeddings equal the official code path's within
  tolerance (TranscriptFormer also against the reference embeddings shipped in its
  repository); embeddings do not depend on which cells share a batch or a file; gene
  coverage per dataset is reported.
- **Environments.** One uv project per model under `envs/`, with its own lock file.
- **Overlap marks** in every table, per model and dataset, from a committed mapping:

| model | D1 | D2 | D3 | D4 |
|---|---|---|---|---|
| scGPT | not found (v1.0) | not found (v1.0) | not found (v1.0) | not found in the Census 2023-05-15 table by DOI or title |
| Geneformer V2 | present (v1.0) | not found, not ruled out (v1.0) | present (v1.0) | preprint DOI present in the corpus table (three rows; contents not identified) |
| UCE | not found | not found | not found | not found |
| TranscriptFormer | Muraro (CEL-seq2) present; others not found | not found | not found | not found |

  All checks are by study, not by cell. Large atlases in the UCE and TranscriptFormer
  corpora (for example Tabula Sapiens) may contain cells of the same tissues under other
  identifiers; this was not checked at cell level and is stated with the marks.

---

## 6. Runs

| Block | Models | Splits | Runs | Where |
|---|---|---|---:|---|
| A. Baselines on new test sets | B0, B1, B2, B3, B4, B5 | D1-donor (4 folds), D4 | 5 x 150 + 5 = 755 | Mac, CPU |
| B. Existing frozen rows on new test sets | scgpt-knn, scgpt-probe, geneformer-knn, geneformer-probe | D1-donor, D4 | 4 x 150 = 600 | GPU pod (D4 embeddings are new; D1 embeddings are in the cache) |
| C. New models on new test sets | uce-knn, uce-probe, tf-knn, tf-probe | D1-donor, D4 | 4 x 150 = 600 | GPU pod |
| D. New models on v1.0 splits | the same four | D1, D2, D3 (OOD and IID, as v1.0) | 4 x 105 = 420 | GPU pod |
| E. Exploratory: fine-tuned scGPT | scgpt-ft | D1-donor (4 folds), D4; full data only | 5 x 5 = 25 | GPU pod, last |

150 = (4 folds + 1 D4 split) x 6 budgets x 5 seeds. B0 runs at full data only, once per
split. No IID split is built for the new test sets. B1 to B5 use their v1.0 configs
unchanged (grids, class weighting, the B2 few-shot rule, B5 semi-supervised in few-shot
runs and marked so). Each (model, dataset) is embedded once in a separate step that fills
the cache alone; head runs then only read the cache and may run several at a time. The
cache gets the file lock left open as a Stage 5 follow-up before any parallel head run.

**Block E (added by MJ, exploratory).** `scgpt-ft` with `configs/models/scgpt_finetune.yaml`
unchanged: six candidates (three learning rates by class weighting) selected on
validation macro-F1, 10 epochs, 3,000 highly variable genes chosen on training cells.
Full data only, seeds 0 to 4, each D1-donor fold and the D4 split, scored on every test
group. It is reported with intervals and without p-values, in no test family, and no
prediction or verdict uses it. It runs after blocks B, C and D are complete and scored,
so that a spend stop cuts it before anything confirmatory.

**Run order on the pod:** smoke and gate; block D embeddings and heads for D1; blocks B
and C; the rest of block D; block E.

---

## 7. Predictions (final, 2026-12-19)

Accepted by MJ on 2026-12-19 as worded below, and committed before any Stage 9 data was
downloaded or any Stage 9 run was made. They are not edited after this commit; a change
would be a dated amendment in `docs/DECISIONS.md` and reported as such.

Each is stated so that it can fail. "Probe" means the linear-probe row of a model; the
four probes are scGPT, Geneformer, UCE and TranscriptFormer.

- **E1 (pancreas: the deficit is about technology). Primary confirmatory test.** On
  D1-donor at full data, the shift contrast C is below zero (Holm over the four probes)
  for at least three of the four probes, with the same sign in all four held-out donors
  for each probe counted.
  *If it fails:* the probes' deficit on pancreas is not specific to technology shift.
- **E2 (blood: the same holds in another tissue). Secondary, supporting test.** On D4 at
  full data, the shift contrast C between the `tech` and the `donor` group is below zero
  (Holm over the four probes) for at least three of the four probes.
  *If E1 holds and E2 fails:* the v1.0 pancreas result looks tissue- or dataset-specific.
  *If both hold:* kind of shift is the better explanation in these two tissues.
- **E3 (newer models repeat the v1.0 pattern). Confirmatory, on a separate question.**
  With the Stage 7 primary rule applied to the two new probes (12 tests per test set,
  Holm): on the two technology-shift test sets (v1.0 D1 OOD and D4 `tech`) neither new
  probe is "FM better" than B1 at full data; on D3 both are "FM better" at full data,
  under cell-level and donor-level intervals.
  *If it fails on the technology side:* a newer frozen model closes the gap that scGPT
  and Geneformer left.

**Where the claim rests (decided by MJ).** Any statement in the write-up about the kind
of shift rests on E1. E2 keeps its rule and is reported with its verdict, but only as
support, for two reasons known before any run: D4's labels were assigned per library and
are not harmonised across technologies, so label noise differs between its test groups;
and its donor group is a single sample. So:
- E1 holds, E2 holds: the claim is made for pancreas and described as supported in blood.
- E1 holds, E2 fails or is not shown: the claim is made for pancreas only, and the report
  says that the supporting test did not agree.
- E1 fails: no claim about the kind of shift is made, whatever E2 shows. An E2 result on
  its own is reported as an observation on D4, with its two limitations.

If the UCE fallback (section 5b) is used, "the UCE probe" in E1 to E3 is the 4-layer
model's probe, and every table says so.

---

## 8. Confirmatory and exploratory

**Primary confirmatory:** E1.

**Confirmatory** (rules fixed in this file; reported whatever the outcome):
- E3 as worded above.
- Primary comparisons on each new test group: each probe minus B1 at k in
  {5, 10, 25, 50, 100, full}; 24 tests per group, Holm within the group.
- New-model primary comparisons on the v1.0 OOD splits of D1, D2 and D3 (12 tests per
  dataset), with donor-level decisions on D3.

**Secondary, supporting:** E2 (rule fixed above; verdict reported; the claim does not
rest on it).

**Pre-specified secondary** (reported, no verdict rests on them): the kNN rows; B2 to B5,
including each probe against the strongest baseline of a cell, which is chosen on the
test set and therefore descriptive, as in Stage 7; per-donor, per-fold and per-technology
scores; the D4 `both` group; technology-level intervals; the shift contrast at the
few-shot budgets. (The D4 split trained on inDrops was in this list until the amendment
of 2026-12-20, section 3b.)

**Exploratory** (labelled as such; unadjusted intervals, no p-values):
- Fine-tuned scGPT at full data on D1-donor and D4 (block E), including its shift
  contrast against B1.
- ~~D4 train-technology by test-technology matrix for B1 and the probes.~~ Dropped by the
  amendment of 2026-12-20 (section 3b), before any D4 run.
- A coarse-label sensitivity on D4: cytotoxic T and NK merged; CD14+ monocytes, CD16+
  monocytes and dendritic cells merged.
- Any comparison between foundation models. Their pretraining overlap differs, so no
  model is called better than another.
- Per-class results, cost against quality, and any combined reading across D1 to D4.

Anything not listed here that is added after a result is seen is post hoc and is reported
as post hoc.

---

## 9. Cost forecast and spend stop

No compute was rented for this plan. The price is the v1.0 pod's, $0.90 per hour for one
RTX 4090 (`configs/compute.yaml`); **VERIFY** the current price at launch. Lines marked
"assumed" have no measurement behind them and must be replaced by the smoke measurement
before the grids start.

| Item | Basis | Hours | USD |
|---|---|---:|---:|
| Environments, downloads (about 15 GB for UCE, 1.8 GB for TF-Sapiens), fidelity checks, smoke | Stages 5 and 6 took 2 to 4 h | 4.0 | 3.60 |
| TranscriptFormer embeddings, 127,201 cells | assumed 10 minutes per 10,000 cells | 2.1 | 1.90 |
| UCE 33-layer embeddings, 127,201 cells, one sampling seed | assumed 60 minutes per 10,000 cells | 12.7 | 11.45 |
| scGPT embeddings for D4, five seeds | measured: a full D2 run with embedding took 0.05 h | 0.3 | 0.25 |
| Geneformer embeddings for D4, 31,021 cells | measured: 12,875 D1 cells in 1,028 s | 0.7 | 0.60 |
| Head runs, 1,620, several at a time | assumed 40 s per run, 8 at a time, doubled | 4.5 | 4.05 |
| Scoring, pushes, time between jobs | Stages 5 to 7 | 3.0 | 2.70 |
| Fine-tuned scGPT, block E: 25 runs, one at a time | measured: the D1 timing run (6,597 training cells) took 0.343 h; scaled by training cells per fold and split, plus 0.05 h per D4 run for its larger test side | 5.5 | 4.95 |
| **Total, point** | | **32.8** | **29.50** |
| **Total with the 1.5 margin** | | | **44.25** |

Block E per seed: folds f1 to f4 at 0.254, 0.167, 0.188 and 0.275 h and D4 at 0.218 h,
1.10 h in all; five seeds, 5.5 h. In Stage 5 the full-data fine-tunes of D2 and D3 took
1.3 to 1.4 times a forecast made this way.

127,201 = 14,784 (D1) + 32,484 (D2) + 48,912 (D3) + 31,021 (D4). Earlier stages ran 1.3 to
2 times over their point forecasts. Baselines (block A) run on the Mac at no cost.
Storage of the network volume, if billed separately, is not counted.

**Where this leaves the stops.** The point total is under MJ's $35 line, so nothing is
cut. With the 1.5 margin it is above the $40 launch stop and just under the $45 hard
stop. If the stage runs over the way earlier stages did, the launch stop is reached
during block E, the last and only exploratory block, and what is not run is reported as
not run.

**Spend stops (decided by MJ):** no new launch at **$40**, hard stop at **$45**,
counted as pod uptime times the hourly price since each pod's start, idle time included,
enforced by `scripts/spend_guard.py` as in Stages 5 to 7.

**Gate inside sub-stage 9c (kept by MJ; thresholds confirmed by MJ, 2026-12-19):** after the smoke runs on D1 (measured memory
and cells per second for UCE and TranscriptFormer on the pod), the forecast is recomputed
from the measurements and printed.
- If UCE's 33-layer model does not fit in 24 GB, the pre-specified fallback of section 5b
  applies (4-layer for every dataset, reported); the forecast is recomputed with it and
  the stage goes on without waiting.
- If the recomputed point total for the **confirmatory work** (everything except
  block E) exceeds **$30**, nothing more is launched and MJ decides.
- If the recomputed point total **including block E** exceeds **$35**, block E is not
  launched without MJ's go-ahead; the confirmatory blocks go on.
- No seed count or dataset is changed without MJ's decision, and no checkpoint other than
  by the fallback above.

---

## 10. Sub-stages and acceptance criteria

One sub-stage per session, one commit each ("Stage 9a: ..."). Each stops at its criteria.

**9a. Data and splits.** D4 built from the files MJ downloads; `d1-donor` and `d4-pbmc`
splits; data card; split tables.
- Every VERIFY item of section 3b is settled by opening the files and logged.
- `make data` builds D4 from the placed files and refuses a hash mismatch; real-data
  tests pass (integer counts, no duplicated barcodes, gene mapping coverage reported).
- Split files are frozen and committed; leakage tests pass, including: no donor on two
  sides of a D1-donor fold; no library on two sides of D4; the two test groups of a fold
  share nothing with train or validation.
- `docs/splits.md` shows the new splits; the v1.0 split files are byte-identical.
- The predictions E1 to E3 are final in section 7 of this file (2026-12-19). They are
  copied word for word into a marked Stage 9 section of the README before 9b.

**9b. Baselines (Mac).** Block A, B0 to B5.
- All 755 runs complete from a clean tree and scored; sanity checks pass (every baseline
  above B0); the scorer reports each test group as its own scope.
- `make score` still reproduces every v1.0 row of `results/summary.parquet` exactly.

**9c. New models: environments, fidelity, smoke, gate.**
- Checkpoint files match the published or first-use hashes; configs carry them.
- The fidelity checks of section 5b pass for both models.
- Smoke on training and validation cells only; measured memory and throughput recorded.
- Re-forecast printed; the gate of section 9 applied; MJ's go-ahead recorded.

**9d. Grids.** Blocks B, C and D, then block E.
- Block E starts only after blocks B, C and D are complete and scored, and only if the
  spend guard allows; if it is cut or stopped part-way, that is reported and its
  complete runs are kept.
- All runs complete from a clean tree, few-shot runs without validation labels, every
  embedding step run alone; nothing dropped without MJ's decision; spend under the stop.
- Scored; sanity checks pass; overlap marks present in every table.

**9e. Analysis and write-up.**
- The analysis code is committed before it is run on real predictions.
- E1, E2 and E3 each get a written verdict from the rules of sections 4 and 7.
- `docs/REPORT_STAGE9.md` is generated from `results/` and holds no typed number; the
  README gains a marked Stage 9 section; the v1.0 report and article are unchanged.
- Limitations stated: four pancreas donors, two PBMC samples, per-library labels in D4,
  pretraining overlap per model, frozen embeddings only, one checkpoint per model.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| UCE 33-layer does not fit on 24 GB | Pre-specified fallback to the 4-layer model for every dataset, reported |
| UCE 33-layer fits but is too slow | The cost gate stops and asks |
| The stage overruns its forecast | Exploratory block E runs last and is the first thing a stop cuts |
| D4 SCP count files turn out to be sampled or not raw | Checked in 9a before splits are frozen; fall back to GEO counts with the official name map, or stop and ask |
| D4 label noise drives the result | Per-technology scores, the coarse-label sensitivity, the limitation stated |
| TranscriptFormer's count clip hurts full-length data | Official recipe kept; reported per technology; no tuning |
| Old pins (UCE: torch 2.1.1) do not run on the pod's driver | Checked first in 9c, before weights are downloaded |
| Result is "it depends" again | Acceptable; E1 to E3 are stated so that each can fail |
