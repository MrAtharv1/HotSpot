.PHONY: setup lint test fetch-data preflight physics-sanity fixtures twin-validate causal-validate decide-validate bench bench-verifier-5 verify demo

UV ?= uv
SEED ?= 42

setup:
	$(UV) venv --python 3.11
	$(UV) pip install -e ".[dev]"

lint:
	$(UV) run ruff check engine scripts
	$(UV) run ruff format --check engine scripts

test:
	$(UV) run pytest

fetch-data:
	$(UV) run python scripts/fetch_data.py --all --synthetic-fallback --seed $(SEED)

preflight:
	$(UV) run python scripts/preflight.py --data-dir data --seed $(SEED) --write-report

physics-sanity:
	$(UV) run python scripts/physics_sanity.py --seed $(SEED)

fixtures:
	$(UV) run python scripts/generate_fixtures.py --seed $(SEED)

twin-validate:
	$(UV) run python scripts/validate_twin.py --data-dir data --seed $(SEED)

causal-validate:
	$(UV) run python scripts/validate_causal.py --seed $(SEED)

decide-validate:
	$(UV) run python scripts/validate_decide.py --seed $(SEED)

bench:
	$(UV) run python scripts/run_benchmark.py --n-seeds 30 --n-transformers 40 --n-days 30 --crew-budget 24.0

bench-verifier-5:
	$(UV) run python scripts/run_benchmark.py --seeds 100,101,102,103,104 --n-transformers 40 --n-days 30 --crew-budget 24.0 --no-sensitivity --out-dir /tmp/hotspot_verifier_5

verify: lint test preflight physics-sanity fixtures twin-validate causal-validate decide-validate bench
	$(UV) run pytest engine/tests/test_truth_isolation.py engine/tests/test_bench.py
	@echo "Phase 6 verification checks completed."

demo:
	@echo "Phase 0 placeholder: API + web demo lands in Phase 8."
	@exit 1