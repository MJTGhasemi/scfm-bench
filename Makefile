.PHONY: setup test lint format typecheck check smoke data splits splits-proposal majority baselines fm score report

setup:
	uv sync --locked

test:
	uv run pytest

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

baselines:
	@echo "make baselines: not implemented until Stage 4 (docs/PLAN.md)" >&2; exit 1

fm:
	@echo "make fm: not implemented until Stage 5 (docs/PLAN.md)" >&2; exit 1

report:
	@echo "make report: not implemented until Stage 7 (docs/PLAN.md)" >&2; exit 1
