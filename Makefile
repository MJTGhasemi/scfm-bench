.PHONY: setup test lint format typecheck check smoke data splits splits-proposal majority baselines fm score sanity report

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
# Download, preprocess and check the three datasets; writes data/manifest.json and
# docs/data_card_*.md. Skips work that is already done; `make data FORCE=1` rebuilds.
data:
	uv run python -m scfm_bench.data.build --config configs/data.yaml $(if $(FORCE),--force)
	uv run pytest -m realdata tests/test_real_data.py

# Freeze the iid, ood and few-shot split files under data/splits/ and write docs/splits.md,
# then run the leakage checks on the frozen files. Frozen files are never overwritten: a
# build that would change them fails. `make splits-proposal OUT=<file>` writes only the
# report, for review before anything is frozen.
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

fm:
	@echo "make fm: not implemented until Stage 5 (docs/PLAN.md)" >&2; exit 1

report:
	@echo "make report: not implemented until Stage 7 (docs/PLAN.md)" >&2; exit 1
