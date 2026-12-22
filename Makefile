.PHONY: stage9-posthoc stage9-embedding-cost stage9-report stage9-analysis stage9-majority stage9-baselines stage9-launch stage9-timing stage9-forecast donor-sensitivity release-docs repro-check analysis followups-prepare followups-score timing-forecast timing-collect fm-default pilot pilot-tokens setup test lint format typecheck check smoke data splits splits-proposal majority baselines fm score sanity report setup-scgpt test-scgpt setup-geneformer test-geneformer fm-geneformer setup-uce setup-transcriptformer embed-inputs test-uce test-transcriptformer embed-uce embed-transcriptformer stage9-gate stage9d-launch stage9d-status

# The scvi extra (scvi-tools, PyTorch) is needed by baseline B5 only. CI installs without
# it (`make setup EXTRAS=`) and skips the B5 tests.
EXTRAS ?= --extra scvi

setup:
	uv sync --locked $(EXTRAS)

# The B5 tests run in a second process: on macOS, PyTorch and LightGBM crash when loaded
# into one process (docs/DECISIONS.md, Stage 4). They are skipped without the scvi extra.
test:
	uv run pytest
	@if uv run python -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('scvi') is None)"; then \
		uv run pytest -m scvi; \
	else \
		echo "scvi extra not installed: B5 tests skipped"; \
	fi

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

check: lint typecheck test

# Dummy model end to end on the synthetic fixture. Written to results/smoke/, apart from
# results/runs/, so the synthetic run is never scored into results/summary.parquet.
smoke:
	uv run python -m scfm_bench.runner --config configs/smoke.yaml --seed 0 --results-dir results/smoke

# Pipeline targets from docs/PLAN.md. The stubs fail until their stage is built.
# Download, preprocess and check the datasets; writes data/manifest.json and
# docs/data_card_*.md. Skips work that is already done; `make data FORCE=1` rebuilds.
# D4 (Stage 9) is built from manually downloaded files in data/raw/d4-pbmc/ and is never
# fetched; without them the build stops after D1 to D3 and lists what is missing.
data:
	uv run python -m scfm_bench.data.build --config configs/data.yaml $(if $(FORCE),--force)
	uv run pytest -m realdata tests/test_real_data.py

# Freeze the iid, ood and few-shot split files under data/splits/ and write docs/splits.md,
# then run the leakage checks on the frozen files. Frozen files are never overwritten: a
# build that would change them fails. `make splits-proposal OUT=<file>` writes only the
# report, for review before anything is frozen. The Stage 9 splits (`shift_splits` in the
# config: D1-donor folds and D4, several test groups each) are built and checked as well.
splits:
	uv run python -m scfm_bench.splits.build --config configs/splits.yaml --freeze
	uv run pytest -m realdata tests/test_real_splits.py

splits-proposal:
	uv run python -m scfm_bench.splits.build --config configs/splits.yaml --propose $(OUT)

# B0 (majority class) on the three real datasets, both splits: the end-to-end check.
# Complete runs are skipped. Run it from a clean git tree, or `make score` refuses the runs.
majority:
	for d in d1-pancreas d2-immune d3-ms; do for s in ood iid; do \
		uv run python -m scfm_bench.runner --config configs/runs/majority_$$d.yaml --seed 0 --split $$s || exit 1; \
	done; done

# Score every complete run under results/runs/ into results/summary.parquet (rebuilt from
# scratch each time), then print the tables generated from it.
score:
	uv run python -m scfm_bench.eval.score --config configs/scoring.yaml
	uv run python -m scfm_bench.report.tables --summary results/summary.parquet
	uv run python -m scfm_bench.report.convergence --runs results/runs

# B0 (above), then B1 to B5 over the grid of configs/experiment.yaml: both splits at full
# data and the few-shot subsets, every seed, one process per run. Complete runs are
# skipped. `make baselines DATASET=d1-pancreas` restricts it to one dataset; `JOBS=8` runs
# eight at a time, and their timings are then recorded as contended. Needs a clean git
# tree, because `make score` refuses runs made from uncommitted code.
baselines: majority
	uv run python -m scfm_bench.grid --config configs/experiment.yaml $(if $(DATASET),--dataset $(DATASET)) $(if $(JOBS),--jobs $(JOBS))

# Exit with status 1 if a baseline does not beat the majority class or scores below its
# OOD score on IID data by more than noise. The same checks are printed by `make score`.
sanity:
	uv run python -m scfm_bench.report.sanity --summary results/summary.parquet

# scGPT (Stage 5) runs in its own environment, envs/scgpt (docs/DECISIONS.md, Stage 5):
# scGPT declares scvi-tools<1.0 and the baselines use scvi-tools 1.4. It needs a CUDA GPU,
# the checkpoint under /workspace/models and the flash-attn wheel under /workspace/wheels.
# On the GPU pod, /workspace is a network file system on which importing torch takes
# minutes, so jobs run from a copy of the same locked environment on local disk
# (SCGPT_LOCAL_ENV); envs/scgpt/.venv is the persistent copy. Both come from envs/scgpt/uv.lock.
SCGPT_LOCAL_ENV ?= /root/venvs/scgpt
SCGPT_PY ?= $(SCGPT_LOCAL_ENV)/bin/python

setup-scgpt:
	cd envs/scgpt && uv sync --locked
	cd envs/scgpt && UV_PROJECT_ENVIRONMENT=$(SCGPT_LOCAL_ENV) uv sync --locked

# The scGPT checks: fidelity to scGPT's own tokenisation, checkpoint loading, embeddings.
test-scgpt:
	$(SCGPT_PY) -m pytest -m "scgpt or gpu" tests/test_scgpt_env.py

# R1, R2 and R3 over the scGPT grids, R3 last. Complete runs are skipped.
# `make fm DATASET=d1-pancreas` is the pilot. `JOBS=n` runs n at a time on the one GPU;
# their timings are then recorded as contended. Needs a clean git tree.
fm:
	for r in knn probe finetune; do \
		$(SCGPT_PY) -m scfm_bench.grid --config configs/experiment_scgpt_$$r.yaml $(if $(DATASET),--dataset $(DATASET)) $(if $(JOBS),--jobs $(JOBS)) || exit 1; \
	done

# The R3 variant scgpt-ft-default (the tutorial's settings, no selection; a post-pilot
# addition, docs/DECISIONS.md). Same options as `fm`.
fm-default:
	$(SCGPT_PY) -m scfm_bench.grid --config configs/experiment_scgpt_finetune_default.yaml $(if $(DATASET),--dataset $(DATASET)) $(if $(JOBS),--jobs $(JOBS))

# The Stage 5 pilot readout, docs/PILOT.md, from run records and the summary. `pilot-tokens`
# (tokens per training cell of every dataset, no labels, no model) is needed once before it.
pilot-tokens:
	uv run python -m scfm_bench.report.pilot tokens

pilot:
	uv run python -m scfm_bench.report.pilot write

# Geneformer (Stage 6, frozen embeddings only) runs in its own environment, envs/geneformer
# (transformers==4.46 and Geneformer's other pins; docs/DECISIONS.md, Stage 6). It needs a
# CUDA GPU and the checkpoint and gene dictionaries under /workspace/models. Jobs run from
# a local-disk copy of the locked environment, as for scGPT. Large files in Geneformer's
# repository are Git LFS objects and are not fetched into the environment.
GENEFORMER_LOCAL_ENV ?= /root/venvs/geneformer
GENEFORMER_PY ?= $(GENEFORMER_LOCAL_ENV)/bin/python

# Only the local-disk copy: a second copy on the volume hit its quota (docs/DECISIONS.md).
setup-geneformer:
	cd envs/geneformer && GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT=$(GENEFORMER_LOCAL_ENV) uv sync --locked

# The Geneformer checks: tokens equal the official tokenizer's on real cells of every
# dataset, embeddings equal the official extractor's, every pretrained weight loads.
test-geneformer:
	$(GENEFORMER_PY) -m pytest -m "geneformer or gpu" tests/test_geneformer_env.py

# R1 then R2 over the Geneformer grids, one run at a time (the embedding cache takes one
# writer). Complete runs are skipped. Needs a clean git tree.
fm-geneformer:
	for r in knn probe; do \
		$(GENEFORMER_PY) -m scfm_bench.grid --config configs/experiment_geneformer_$$r.yaml $(if $(DATASET),--dataset $(DATASET)) --jobs 1 || exit 1; \
	done

# Stage 7. `analysis` computes every comparison from saved predictions (eval/stage7.py: the
# two-level bootstrap over seeds and test cells, 10,000 replicates, about two minutes on
# 18 cores; JOBS sets the processes) into results/analysis/. `report` runs it, then writes
# docs/REPORT.md, docs/REPORT_TABLES.md and docs/figures/ from results/ only.
ANALYSIS_JOBS ?= 8
analysis:
	uv run python -m scfm_bench.eval.stage7 --runs results/runs --out results/analysis --jobs $(ANALYSIS_JOBS)

# Post-hoc sensitivity analysis (docs/DECISIONS.md, 2026-12-10): the D3 primary comparisons
# and the D3 rows of H1 with test donors, not cells, as the resampled unit. Needs the saved
# predictions and the processed D3 file; adds results/analysis/donor_d3*.
donor-sensitivity:
	uv run python -m scfm_bench.eval.donor_sensitivity --runs results/runs --out results/analysis

report: analysis
	uv run python -m scfm_bench.report.stage7

# Stage 7 follow-ups (b), (c), (d): `followups-prepare` writes their splits, configs and
# plan (results/followups/plan.json; needs the data and the embedding caches); the runs are
# made with scripts/run_followups.py; `followups-score` writes the Geneformer kNN diagnosis
# (training and validation cells) and scores the runs into results/analysis/.
followups-prepare:
	uv run python -m scfm_bench.analysis.followups prepare --out results/followups

followups-score:
	uv run python -m scfm_bench.analysis.gf_knn_diag --out results/analysis/gf_knn_diag.json
	uv run python -m scfm_bench.eval.followups --followups results/followups --out results/analysis

# Stage 7 timing pass: forecast first, then one OOD run per model and dataset, alone, into
# results/timing/ (scripts/timing_pass.py), then collect results/timing/timings.parquet.
timing-forecast:
	uv run python scripts/forecast_timing.py --without-k25

timing-collect:
	uv run python -m scfm_bench.analysis.timing --timing results/timing

# Stage 8. `release-docs` writes README.md, docs/ARTICLE.md and docs/WEBSITE_CARD.md from the
# templates under docs/report/ and the committed result tables (report/release.py); it runs
# no analysis. `make release-docs CHECK=1` writes nothing and fails if a file is out of date.
release-docs:
	uv run python -m scfm_bench.report.release $(if $(CHECK),--check)

# The fresh-clone check, run from a fresh clone (scripts/repro_check.py): setup, data,
# check, splits, then the D1 seed-0 OOD baselines compared with the stored runs under
# STORED. Writes OUT (docs/repro_check.json in the working repository).
repro-check:
	python3 scripts/repro_check.py run --stored $(STORED) --out $(OUT)

# Stage 9, block A (docs/PLAN_STAGE9.md section 6): B0 to B5 on the four D1-donor folds and
# on D4, 755 runs, CPU. Resumable: a complete run whose saved predictions match the hash in
# its record is skipped; one that fails that check stops the grid and nothing is deleted.
# Needs a clean git tree. `make stage9-launch` starts `stage9-baselines` detached from the
# terminal, under caffeinate, with its log in results/logs/ (scripts/launch_stage9_baselines.sh);
# running it again after an interruption resumes. JOBS as for `baselines`.
STAGE9_SPLITS = d1-donor-f1 d1-donor-f2 d1-donor-f3 d1-donor-f4 d4-pbmc

stage9-majority:
	for d in $(STAGE9_SPLITS); do \
		uv run python -m scfm_bench.runner --config configs/runs/majority_$$d.yaml --seed 0 || exit 1; \
	done

stage9-baselines: stage9-majority
	uv run python -m scfm_bench.grid --config configs/experiment_stage9_baselines.yaml $(if $(JOBS),--jobs $(JOBS))

stage9-launch:
	sh scripts/launch_stage9_baselines.sh $(JOBS)

# Before the launch: one full-data run and one k=100 run of every baseline on one D1-donor
# fold and on D4, alone, into results/timing_stage9/ (never results/runs/), then the
# forecast of the 755 runs from those measured times (scripts/stage9_baseline_timing.py).
stage9-timing:
	uv run python scripts/stage9_baseline_timing.py run

stage9-forecast:
	uv run python scripts/stage9_baseline_timing.py forecast

# Stage 9, sub-stage 9c: UCE and TranscriptFormer, each in its own environment on local disk.
# Their pins exclude this repository's numpy and anndata, so cells reach them as label-free
# .npz files (`embed-inputs`) and head runs read the embedding cache from the main environment.
UCE_COMMIT = 9c416007be15ad6753dc84af4468c1dc10421ab9
UCE_SRC = /workspace/vendor/uce-src-$(UCE_COMMIT)
UCE_LOCAL_ENV ?= /root/venvs/uce
TF_LOCAL_ENV ?= /root/venvs/transcriptformer
EMBED_INPUTS ?= /root/embed_inputs
EMBED_DATASETS = d1-pancreas d2-immune d3-ms d4-pbmc

setup-uce:
	test -d $(UCE_SRC) || (git clone https://github.com/snap-stanford/UCE $(UCE_SRC) && git -C $(UCE_SRC) checkout $(UCE_COMMIT))
	cd envs/uce && UV_PROJECT_ENVIRONMENT=$(UCE_LOCAL_ENV) uv sync --locked

setup-transcriptformer:
	cd envs/transcriptformer && UV_PROJECT_ENVIRONMENT=$(TF_LOCAL_ENV) uv sync --locked

# <dataset>.npz holds every cell; <dataset>.trainval.npz only training and validation cells
# (of the IID split where there is one, else the OOD split), for the tests and the smoke.
embed-inputs:
	for d in $(EMBED_DATASETS); do \
		uv run python -m scfm_bench.models.frozen.export --dataset configs/runs/$$d.dataset.yaml --out $(EMBED_INPUTS)/$$d.npz || exit 1; \
		if [ $$d = d4-pbmc ]; then s=ood; else s=iid; fi; \
		uv run python -m scfm_bench.models.frozen.export --dataset configs/runs/$$d.dataset.yaml --split $$s --sides train val --out $(EMBED_INPUTS)/$$d.trainval.npz || exit 1; \
	done

# The fidelity checks: the adapters against the authors' own code, on real cells.
test-uce:
	SCFM_EMBED_INPUTS=$(EMBED_INPUTS) $(UCE_LOCAL_ENV)/bin/python -m pytest -s -m uce tests/test_uce_env.py

test-transcriptformer:
	SCFM_EMBED_INPUTS=$(EMBED_INPUTS) $(TF_LOCAL_ENV)/bin/python -m pytest -s -m transcriptformer tests/test_transcriptformer_env.py

# Fill the embedding cache, one dataset after another; cells already cached are skipped.
embed-uce:
	for d in $(EMBED_DATASETS); do $(UCE_LOCAL_ENV)/bin/python -m scfm_bench.models.uce.embed --input $(EMBED_INPUTS)/$$d.npz || exit 1; done

embed-transcriptformer:
	for d in $(EMBED_DATASETS); do $(TF_LOCAL_ENV)/bin/python -m scfm_bench.models.transcriptformer.embed --input $(EMBED_INPUTS)/$$d.npz || exit 1; done

# The gate: the forecast recomputed from the smoke files (results/smoke_stage9/) and the v1.0
# run records. Exits with status 1 if a limit of docs/PLAN_STAGE9.md section 9 is exceeded.
stage9-gate:
	uv run python scripts/stage9_gate_forecast.py

# Sub-stage 9d: every embedding cache filled alone and sealed, then the head runs of blocks
# B, C and D, then block E (scripts/stage9d_pipeline.sh; configs/stage9d.yaml). Detached under
# tmux, resumable, log in results/logs/stage9d.log. `stage9d-status` is the progress check.
stage9d-launch:
	sh scripts/launch_stage9d.sh

stage9d-status:
	@UV_PROJECT_ENVIRONMENT=$${UV_PROJECT_ENVIRONMENT:-/root/venvs/main} UV_CACHE_DIR=$${UV_CACHE_DIR:-/root/.cache/uv} uv run --no-sync python scripts/stage9d.py status

# Sub-stage 9e: the Stage 9 analysis from saved predictions (eval/stage9.py; rules in
# docs/PLAN_STAGE9.md sections 4, 7 and 8; settings in configs/stage9_analysis.yaml). Needs
# `make score` first (seed means are checked against results/summary.parquet) and a clean
# git tree: it refuses to run from uncommitted code. Writes results/analysis_stage9/,
# including the verdicts on E1 to E3 in meta.json.
stage9-analysis:
	uv run python -m scfm_bench.eval.stage9 --config configs/stage9_analysis.yaml --jobs $(ANALYSIS_JOBS)

# docs/REPORT_STAGE9.md from results/analysis_stage9/ and the summary (report/stage9.py); it
# runs no analysis. `make stage9-report CHECK=1` writes nothing and fails if it is out of
# date. The README's Stage 9 section is written by `make release-docs`.
stage9-report:
	uv run python -m scfm_bench.report.stage9 $(if $(CHECK),--check)


# Post-hoc exploratory additions to Stage 9 (docs/DECISIONS.md, 2026-12-22; not in the plan).
# `stage9-posthoc`: each probe minus B1 per test technology, from the saved predictions of
# runs already in the summary (eval/stage9_posthoc.py); needs a clean git tree.
# `stage9-embedding-cost`: the cost table of the UCE and TranscriptFormer embeddings from
# results/cache and results/logs/stage9d.log, which are copies of the pod's records and not
# in git. Both write small tables into results/analysis_stage9/ for `make stage9-report`.
stage9-posthoc:
	uv run python -m scfm_bench.eval.stage9_posthoc --config configs/stage9_posthoc.yaml --jobs $(ANALYSIS_JOBS)

stage9-embedding-cost:
	uv run python -m scfm_bench.analysis.embedding_cost
