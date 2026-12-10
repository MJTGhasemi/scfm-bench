# Stage 7 summary for review

**State: interim, written 2026-12-10 02:55 UTC while the timing pass was still running.**
This file is written by hand at MJ's request (2026-12-10). Its numbers are copied from
generated outputs and none is computed here: sections 2 and 3 from `docs/REPORT.md`,
section 5 from `results/analysis/followup_*.parquet` and `gf_knn_diag.json`, section 4
from the timing pass's launcher log. Where this file and `docs/REPORT.md` differ,
`docs/REPORT.md` is right.

## 1. Status

- **Timing pass:** 25 of 36 runs done (D1 and D2 complete, D3 majority done). D3 logistic
  regression started about 02:22 UTC; ten more D3 runs follow it.
- **Cost table and cost figure:** not generated yet. Section 6 of `docs/REPORT.md` still
  reads "The timing pass has not run yet."
- **Pushed:** `8f2d791` on `origin/main` (plan, main tables, verdicts, figures). Four later
  commits (`4cacb23`, `79068cb`, `d2fa9e2`, `c2abb43`) are local only.
- **Report:** `docs/REPORT.md` was last generated at 17:16 UTC on 2026-12-09, before the
  follow-ups finished, so its section 7 does not yet show (b), (c) and (d).
- **README:** at `c2abb43` it says Stage 7 is complete; that becomes true only after the
  final push.

## 2. What was run

- **Inputs:** 1,161 complete runs (531 baseline, 420 scGPT, 210 Geneformer) on D1
  pancreas, D2 immune and D3 multiple sclerosis. Rescoring reproduced the committed
  summary exactly.
- **Plan first:** the analysis plan was committed and pushed (`5778c0b`, `a0e910f`) before
  any test-set comparison was computed.
- **Statistics:** seed-mean macro-F1 with a two-level bootstrap over seeds and test cells,
  10,000 replicates (generator seed 20261209), 95% percentile intervals, Holm at 0.05
  within each dataset.
- **Primary comparison:** four foundation-model (FM) rows (`scgpt-ft`,
  `scgpt-ft-default`, `scgpt-probe`, `geneformer-probe`) against logistic regression (B1)
  at six label budgets, out of distribution (OOD).
- **Follow-ups:** 105 runs (b 40, c 35, d 30), all complete, from a clean tree at
  `4cacb23`.
- **Local check on `8f2d791`:** 304 tests passed, 3 skipped (torch-free clone).

## 3. Verdicts

Primary decisions (FM minus B1, after Holm, 24 tests per dataset):

| dataset | FM better | no difference shown | B1 better |
|---|---|---|---|
| d1-pancreas | 0 | 1 | 23 |
| d2-immune | 4 | 16 | 4 |
| d3-ms | 24 | 0 | 0 |

### H1 does not hold

It holds on 1 of 3 datasets; at least 2 were needed. Test: at full labels, the upper bound
of the 95% interval on (comparator minus B1) is at most +0.02, for the best FM and for
both scGPT fine-tuning variants.

| dataset | comparator | comparator minus B1 [95% CI] | H1 on dataset |
|---|---|---|---|
| d1-pancreas | scgpt-ft (best FM) | -0.029 [-0.077, +0.008] | holds |
| d1-pancreas | scgpt-ft-default | -0.060 [-0.116, -0.012] | holds |
| d2-immune | geneformer-knn (best FM) | +0.047 [+0.024, +0.074] | does not hold |
| d2-immune | scgpt-ft | +0.027 [-0.003, +0.058] | does not hold |
| d2-immune | scgpt-ft-default | +0.017 [-0.012, +0.051] | does not hold |
| d3-ms | geneformer-probe (best FM) | +0.093 [+0.086, +0.100] | does not hold |
| d3-ms | scgpt-ft | +0.066 [+0.056, +0.075] | does not hold |
| d3-ms | scgpt-ft-default | +0.037 [+0.013, +0.058] | does not hold |

### H2 holds

Supported in 7, contradicted in 4 and not shown in 1 of 12 (model, dataset) pairs.
Contrast: mean advantage over B1 at k in {5, 10, 25} minus mean advantage at k in
{50, 100, full}. All four D1 pairs are contradicted because no FM row beats B1 there.

| dataset | model | contrast [95% CI] | largest advantage | outcome |
|---|---|---|---|---|
| d1-pancreas | scgpt-ft | +0.003 [-0.029, +0.038] | -0.029 at full | contradicted |
| d1-pancreas | scgpt-ft-default | -0.071 [-0.100, -0.044] | -0.060 at full | contradicted |
| d1-pancreas | scgpt-probe | -0.044 [-0.066, -0.023] | -0.228 at full | contradicted |
| d1-pancreas | geneformer-probe | -0.143 [-0.175, -0.111] | -0.173 at full | contradicted |
| d2-immune | scgpt-ft | +0.081 [+0.046, +0.112] | +0.166 at k=5 | supported |
| d2-immune | scgpt-ft-default | +0.055 [+0.028, +0.079] | +0.071 at k=5 | not shown |
| d2-immune | scgpt-probe | +0.082 [+0.048, +0.122] | +0.145 at k=5 | supported |
| d2-immune | geneformer-probe | +0.080 [+0.048, +0.119] | +0.119 at k=5 | supported |
| d3-ms | scgpt-ft | +0.056 [+0.046, +0.066] | +0.185 at k=5 | supported |
| d3-ms | scgpt-ft-default | +0.036 [+0.018, +0.054] | +0.103 at k=5 | supported |
| d3-ms | scgpt-probe | +0.073 [+0.061, +0.083] | +0.223 at k=5 | supported |
| d3-ms | geneformer-probe | +0.068 [+0.055, +0.077] | +0.222 at k=5 | supported |

### H3 mixed

An FM gap (in-distribution minus OOD macro-F1, full data) is smaller than B1's on 1 of 3
datasets (D3). H3 holds at 0, does not hold at 2 or more, is mixed at 1.

| dataset | model | gap(FM) minus gap(B1) [95% CI] | Holm p | result |
|---|---|---|---|---|
| d1-pancreas | scgpt-ft | +0.024 [-0.013, +0.071] | 0.2964 | no difference shown |
| d1-pancreas | scgpt-ft-default | +0.048 [-0.001, +0.108] | 0.1216 | no difference shown |
| d1-pancreas | scgpt-probe | +0.155 [+0.128, +0.181] | 0.0008 | FM gap larger |
| d1-pancreas | geneformer-probe | +0.162 [+0.136, +0.191] | 0.0008 | FM gap larger |
| d2-immune | scgpt-ft | -0.008 [-0.038, +0.022] | 1.0000 | no difference shown |
| d2-immune | scgpt-ft-default | -0.006 [-0.038, +0.022] | 1.0000 | no difference shown |
| d2-immune | scgpt-probe | +0.008 [-0.019, +0.033] | 1.0000 | no difference shown |
| d2-immune | geneformer-probe | +0.022 [-0.009, +0.053] | 0.6199 | no difference shown |
| d3-ms | scgpt-ft | -0.025 [-0.039, -0.011] | 0.0012 | FM gap smaller |
| d3-ms | scgpt-ft-default | -0.017 [-0.039, +0.007] | 0.1544 | no difference shown |
| d3-ms | scgpt-probe | -0.024 [-0.036, -0.012] | 0.0012 | FM gap smaller |
| d3-ms | geneformer-probe | -0.039 [-0.051, -0.027] | 0.0008 | FM gap smaller |

## 4. Timing pass and cost

- **Forecast:** the full pass (69 runs) was forecast at $13.47, over the $10 limit, so the
  k=25 runs were dropped by MJ's rule. The remaining 36 full-data runs were forecast at
  10.80 h and $9.72.
- **Set-up:** one run at a time, seed 0, empty caches, 17 threads (the container's CPU
  quota is 17.85), launched 18:21 UTC on 2026-12-09 from a clean tree at `d2fa9e2`.
- **Progress:** the 25 finished runs took 8.0 h against a forecast of 6.4 h.
- **Logistic regression overran its forecast:** 36.8 min on D1 (forecast 14.9) and
  204.1 min on D2 (forecast 66.0).

Provisional wall-clock times from the launcher log (`launcher_s`), at $0.90 per hour. The
cost table of `docs/REPORT.md` will use each run's own recorded time and replaces this one.

| model | D1 min | D1 $ | D2 min | D2 $ |
|---|---|---|---|---|
| majority | 0.2 | <0.01 | 0.2 | <0.01 |
| lr (B1) | 36.8 | 0.55 | 204.1 | 3.06 |
| pca-knn | 0.2 | <0.01 | 0.2 | <0.01 |
| mlp | 2.1 | 0.03 | 1.7 | 0.03 |
| lightgbm | 3.3 | 0.05 | 7.7 | 0.11 |
| scvi-lr | 7.4 | 0.11 | 14.1 | 0.21 |
| scgpt-knn | 3.9 | 0.06 | 3.2 | 0.05 |
| scgpt-probe | 4.2 | 0.06 | 3.6 | 0.05 |
| scgpt-ft | 20.7 | 0.31 | 72.3 | 1.08 |
| scgpt-ft-default | 5.5 | 0.08 | 17.5 | 0.26 |
| geneformer-knn | 17.2 | 0.26 | 16.6 | 0.25 |
| geneformer-probe | 18.5 | 0.28 | 19.3 | 0.29 |

## 5. Follow-ups

### (b) Why B1 scores higher from few-shot subsets than from full data

Full data minus k=100: -0.021 [-0.037, -0.007] on D1 and -0.032 [-0.055, -0.011] on D2.

| contrast | D1 | D2 |
|---|---|---|
| balanced 250 minus random 250 | +0.014 [+0.005, +0.025] | +0.019 [+0.001, +0.037] |
| balanced 1000 minus random 1000 | +0.007 [-0.000, +0.014] | +0.008 [-0.007, +0.019] |
| balanced 250 minus full | +0.006 [-0.004, +0.019] | +0.039 [+0.019, +0.062] |
| balanced 1000 minus full | +0.002 [-0.004, +0.008] | +0.034 [+0.018, +0.053] |
| random 250 minus full | -0.008 [-0.016, -0.000] | +0.020 [+0.001, +0.041] |
| random 1000 minus full | -0.004 [-0.010, +0.001] | +0.026 [+0.009, +0.047] |

- **D2:** class imbalance is part of the answer, not all of it: random subsamples, which
  keep the full set's class proportions, also beat full data. An under-regularised
  full-data fit is a candidate explanation that these runs do not test.
- **D1:** class balance does not explain it; no subsample reproduces the k=100 advantage.

### (c) Geneformer kNN on D1: raw against unit-length embeddings

- **Validation:** macro-F1 moves from 0.939 to 0.944 on the OOD split and from 0.905 to
  0.903 on the in-distribution split.
- **The norm tracks depth:** Spearman 0.83 with total counts and 0.87 with detected genes
  (OOD training cells).
- **Test:** the unit-length rows are slightly below the rows as run at every OOD budget
  (-0.006 to -0.017); at full data 0.369 against 0.386, difference -0.017
  [-0.022, -0.012].
- **Conclusion:** embedding scale does not explain the weak D1 result. The main rows
  stand as run.

### (d) D3 sensitivity: uncertain labels and removed classes

Both probes stay ahead of B1 under both variants. The test sets differ between variants,
so the leads are not compared across rows.

| variant | classes | B1 | scgpt-probe minus B1 | geneformer-probe minus B1 |
|---|---|---|---|---|
| main, as run | 19 | 0.834 | +0.069 [+0.061, +0.077] | +0.093 [+0.086, +0.100] |
| labels ending in "?" removed | 17 | 0.822 | +0.087 [+0.078, +0.096] | +0.109 [+0.102, +0.116] |
| T cell and oligodendrocyte B kept | 21 | 0.744 | +0.102 [+0.093, +0.111] | +0.124 [+0.117, +0.131] |

### (e) Pretraining overlap (written section, no runs)

Geneformer's pretraining corpus lists the source studies of D1 and D3; D2 was not found by
DOI but is not ruled out. scGPT's corpus has none of the three.

- **D1:** a baseline win over Geneformer is, if anything, conservative.
- **D3:** Geneformer's lead is not clean evidence of transfer. scGPT is the cleaner
  witness: three of its primary rows are ahead of B1 at every budget.
- **Geneformer against scGPT** on D1 and D3 is confounded and is not interpreted.
- **Limit:** the overlap was matched by study DOI, not by cell, and no overlap-free
  Geneformer checkpoint was run.

## 6. Dropped or not done

- **Dropped:** the k=25 timing runs (33 runs), by the $10 forecast rule; the cost column
  covers full data only.
- **Cut in an earlier stage:** Geneformer fine-tuning.
- **Not run:** the figure palette validator (the pod has no node; MJ decided on
  2026-12-10 to skip it). Every figure has a table with the same numbers.
- **Not confirmed:** the GitHub CI result for the pushed commits; the same checks passed
  in a fresh local clone.

## 7. Spend

The stops count all spend since the pod started (2026-12-09 15:10:16 UTC, $0.90 per hour,
idle time included). They were $18 (no new launch) and $22 (hard stop), and were raised by
MJ on 2026-12-10 to $22 and $26. Billed at 02:52 UTC on 2026-12-10: $10.53.

## 8. Commits

Pushed: `8f2d791` on `origin/main`. Local only at the time of writing: `4cacb23`,
`79068cb`, `d2fa9e2`, `c2abb43`.
