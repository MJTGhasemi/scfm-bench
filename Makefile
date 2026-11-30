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

# Dummy model end to end on the synthetic fixture.
smoke:
	uv run python -m scfm_bench.runner --config configs/smoke.yaml --seed 0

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

# B0 (majority class) on the three real datasets, OOD split: the end-to-end check.
majority:
	for d in d1-pancreas d2-immune d3-ms; do \
		uv run python -m scfm_bench.runner --config configs/runs/majority_$$d.yaml --seed 0 || exit 1; \
	done

score:
	@echo "make score: not implemented until Stage 3 (docs/PLAN.md)" >&2; exit 1

baselines:
	@echo "make baselines: not implemented until Stage 4 (docs/PLAN.md)" >&2; exit 1

fm:
	@echo "make fm: not implemented until Stage 5 (docs/PLAN.md)" >&2; exit 1

report:
	@echo "make report: not implemented until Stage 7 (docs/PLAN.md)" >&2; exit 1
