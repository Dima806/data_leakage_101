.PHONY: help setup sync lint format check typecheck test test-cov \
        notebooks run lab clean reset ci dev

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## First-time setup (install uv if missing, sync deps, register kernel)
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync --all-extras
	uv run python -m ipykernel install --user --name data-leakage-101
	@echo "\n✅ Ready. Run 'make test'."

sync: ## Sync deps
	uv sync --all-extras

lint: format check typecheck ## All linters (format + check + typecheck)
format: ## ruff format
	uv run ruff format src/ tests/ app/
check: ## ruff check (autofix)
	uv run ruff check --fix src/ tests/ app/
typecheck: ## ty check
	uv run ty check src/

test: ## pytest
	uv run pytest
test-cov: ## pytest with coverage
	uv run pytest --cov=src --cov-report=term-missing

notebooks: ## Execute all notebooks (< 3 min each)
	@for nb in notebooks/0*.ipynb; do \
		echo "▶ Executing $$nb ..."; \
		uv run jupyter nbconvert --to notebook --execute \
			--ExecutePreprocessor.timeout=180 "$$nb" || exit 1; \
	done
	@echo "\n✅ All notebooks executed."

run: ## Streamlit app (:8501)
	uv run streamlit run app/streamlit_app.py --server.port 8501
lab: ## JupyterLab (:8888)
	uv run jupyter lab --no-browser --port 8888

clean: ## Remove caches and build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache .ty_cache htmlcov .coverage .pytest_cache .ruff_cache
	@echo "🧹 Cleaned."
reset: clean ## Full reset (also remove .venv)
	rm -rf .venv

ci: sync lint test ## CI (sync + lint + test)
dev: lint test ## Fast local loop (lint + test)
