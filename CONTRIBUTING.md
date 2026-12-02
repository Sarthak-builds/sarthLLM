# Contributing

SarthLLM is a small, readable codebase. Changes should keep it that way. Read
[`docs/project-structure.md`](docs/project-structure.md) and [`GLOSSARY.md`](GLOSSARY.md) first.

## Setup

The full walkthrough (three setups, environment variables, weights) is in
[`docs/getting-started.md`](docs/getting-started.md); every command is in
[`docs/commands.md`](docs/commands.md).

```bash
# Python (3.10+; the repo pins a version in .python-version)
uv sync --extra dev

# Web (Node 22+)
npm install
```

Copy `.env.example` to `.env` only if you need Hub or Kaggle access, and read
[`SECURITY.md`](SECURITY.md) before touching credentials.

## Checks to run before opening a PR

```bash
# Python
uv run pytest --cov            # fails below 90% coverage
uv run ruff check .
uv run ruff format --check .   # `uv run ruff format .` fixes it

# Web (only if you touched apps/web)
npm run web:typecheck
npm run web:lint
npm run web:test
npm run web:build
```

`npm run web:e2e` runs the Playwright smoke test and needs a browser installed. `make ci` runs
everything above. CI also builds the Docker image and smoke-tests it; `make docker-build` does the
same locally. Install the hooks once with `uv run pre-commit install` (they run ruff, ruff-format
and gitleaks).

## Working agreements

- **Settings live in configs.** Add a hyperparameter to `configs/*.yaml` or `model/config.py`, not to a
  function default. Derived numbers are computed, not copied.
- **Numbers in docs are real.** Take them from `artifacts/eval/*.json`, `configs/*.yaml` or
  `apps/web/src/data/project.json`. Mark estimates as estimates and subset results as subsets.
- **Test importable code.** New logic in `src/sarthllm/` gets a test in `tests/`, using the tiny
  synthetic shards from `tests/conftest.py`. Tests must run on CPU without network access.
- **Regenerate site data** after new runs or evaluations: `uv run python scripts/build_site_data.py`.
  The shape of `project.json` is a contract with `apps/web/src/data/types.ts`.
- **No secrets, ever.** Names only (`HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`).
- **Match the style:** ruff line length 100, a one-line header comment per file, descriptive names.
- Do not change a [locked setting](GLOSSARY.md) of a run in progress
  ([ADR-0009](docs/adr/0009-checkpoints-hub-sync-and-resume.md)).

## Recording decisions

Write an ADR when a decision is hard to reverse, surprising without context, and a real trade-off.

1. Copy [`docs/adr/0000-template.md`](docs/adr/0000-template.md) to the next free number,
   for example `docs/adr/0017-short-slug.md`.
2. Fill in Status, Context, Decision, Consequences and Alternatives. Use glossary terms.
3. Add it to the table in [`docs/adr/README.md`](docs/adr/README.md).
4. To reverse a decision, write a new ADR and mark the old one `superseded by ADR-NNNN`. Do not delete
   history.

New domain terms go in [`GLOSSARY.md`](GLOSSARY.md), without implementation detail.

## Commits and pull requests

- Small, focused PRs against `main`, one concern each.
- Commit messages: imperative summary line, then a short body explaining *why*.
- Describe how you verified the change (commands and results). Say so plainly if something was not
  tested.
- Do not commit anything under `artifacts/` except files the repository already tracks, and never
  commit model weights or `.env`.
