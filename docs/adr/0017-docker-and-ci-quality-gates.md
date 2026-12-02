# ADR-0017: CPU Docker image for the dashboard, and CI quality gates

- **Status:** accepted
- **Date:** 2026-12-02

## Context

Until now the only way to see the project was to install Python, uv and Node and run two
processes. The code was also checked only by `ruff check` and `pytest`: formatting drifted (45
files were unformatted), nothing guaranteed the website build and the Python server still worked
together, and no test covered the deployment files.

## Decision

- **One CPU image** (`Dockerfile`, multi-stage). Stage one builds the web app with Node. Stage two
  is `python:3.11-slim` with CPU-only PyTorch, the package, the built site and `serve_frontend.py`.
  It runs as a non-root user and has a health check on `/api/health`.
- **Weights are never baked in.** They are large and private. `docker-compose.yml` mounts
  `./artifacts` read-only, and passes only `HF_TOKEN` (so the base model can download from the
  private Hub repo). Kaggle credentials are deliberately not passed to the container.
- **CI gates** (`.github/workflows/ci.yml`): `ruff check`, `ruff format --check`, pytest with a 90%
  coverage floor, the web lint/typecheck/unit/build/Playwright checks, a gitleaks secret scan, and a
  Docker job that builds the image and smoke-tests the running container.
- **Formatting is enforced**, locally by pre-commit (`ruff-format`) and in CI, after a one-off
  repo-wide reformat.
- **Hygiene tests** (`tests/test_repo_hygiene.py`) assert the properties of these files that matter:
  secrets are excluded from the build context, the image is non-root, compose passes only the Hub
  token, and CI runs the promised checks.

## Consequences

- Anyone can run the site and playground with `docker compose up --build`; no local toolchain.
- The image serves the playground on CPU, which is slow. GPU serving is out of scope.
- SFT weights are only read from `artifacts/runs/sft/best.pt`, so the Editor mode in the container
  needs that file mounted.
- A formatting-only commit sits in history; `git blame` needs `--ignore-rev` for it if that matters.
- The 90% coverage floor can fail a PR that adds untested code. That is the intent.
- The Docker job is the only place the image is built and run; it was not built on the author's
  machine (no Docker daemon there), so the first CI run is the first real test.

## Alternatives considered

- **Bake weights into the image:** reproducible, but a 0.5 GB private artifact in every layer and
  registry copy.
- **CUDA base image:** much larger, and CI runners have no GPU to test it.
- **`pip install` in the final stage without a multi-stage build:** would ship Node and the build
  toolchain for no benefit.
- **Only local pre-commit, no CI format check:** easy to bypass.
