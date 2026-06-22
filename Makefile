.PHONY: check fix test lint typecheck format-check boundary-check lock docs docs-serve docs-strict

check: lock format-check lint typecheck boundary-check test docs-strict

lock:
	uv lock --check

format-check:
	uv run ruff format --check src/ tests/

lint:
	uv run ruff check src/ tests/

typecheck:
	uv run pyright src/lethe/

boundary-check:
	@echo "Checking architectural boundaries..."
	@! rg "from lethe\.graph\.store" src/lethe/tools/ 2>/dev/null || (echo "P6 VIOLATION: tools/ → store" && exit 1)
	@! rg "from lethe\.graph" src/lethe/llm/ 2>/dev/null || (echo "P7 VIOLATION: llm/ → graph/" && exit 1)
	@! rg "from lethe\.(graph\.store|graph\.queries|din|llm|loop)" src/lethe/embed/ --glob '!embed_text.py' 2>/dev/null || (echo "P8 VIOLATION: embed/ → infra (graph.schema + embed_text→llm allowed)" && exit 1)
	@! rg "from lethe\.(embed|llm)" src/lethe/din/ 2>/dev/null || (echo "P4 VIOLATION: din/ → embed/llm" && exit 1)
	@! rg "from lethe\.graph\.store" src/lethe/din/ 2>/dev/null || (echo "P4b VIOLATION: din/ → graph.store (read-only)" && exit 1)
	@! rg "from lethe\.(loop|din)" src/lethe/search/ 2>/dev/null || (echo "P1 VIOLATION: search/ → loop layer" && exit 1)
	@! rg "from lethe\.llm" src/lethe/context/ 2>/dev/null || (echo "P9 VIOLATION: context/ → llm/" && exit 1)
	@! rg "from lethe\.(loop|tools|main)" src/lethe/drivers/ 2>/dev/null || (echo "P11 VIOLATION: drivers/ → orchestration layer" && exit 1)
	@echo "All boundary checks passed."

fix:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

test:
	uv run pytest tests/ -x --tb=short -m "not integration and not llm"

docs:
	zensical build

docs-strict:
	zensical build --strict

docs-serve:
	zensical serve
