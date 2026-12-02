.PHONY: setup lint fmt test web-test e2e site-data serve ci

setup:
	uv sync --extra dev
	npm ci

lint:
	uv run ruff check .
	uv run ruff format --check .
	npm run web:lint

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest --cov

web-test:
	npm run web:typecheck
	npm run web:test

e2e:
	npm run web:e2e

site-data:
	uv run python scripts/build_site_data.py

serve:
	uv run python scripts/serve_frontend.py

ci: lint test web-test e2e
	npm run web:build
