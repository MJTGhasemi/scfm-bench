.PHONY: setup test lint format typecheck check smoke data splits baselines fm score report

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

# Dummy model end to end on the synthetic fixture.
smoke:
	uv run python -m scfm_bench.runner --config configs/smoke.yaml --seed 0

# Pipeline targets from docs/PLAN.md. Each fails until its stage is built.
data:
	@echo "make data: not implemented until Stage 1 (docs/PLAN.md)" >&2; exit 1

splits:
	@echo "make splits: not implemented until Stage 2 (docs/PLAN.md)" >&2; exit 1

score:
	@echo "make score: not implemented until Stage 3 (docs/PLAN.md)" >&2; exit 1

baselines:
	@echo "make baselines: not implemented until Stage 4 (docs/PLAN.md)" >&2; exit 1

fm:
	@echo "make fm: not implemented until Stage 5 (docs/PLAN.md)" >&2; exit 1

report:
	@echo "make report: not implemented until Stage 7 (docs/PLAN.md)" >&2; exit 1
