# ADR-0001: Light monorepo: Python at the root, web app in `apps/web`

- **Status:** accepted
- **Date:** 2026-11-30

## Context

SarthLLM started as a pure Python project with a dependency-free `frontend/` folder. The project now
has an interactive architecture site (routes `/`, `/architecture`, `/data`, `/training`,
`/evaluation`, `/playground`) that needs a real build toolchain (Vite, React, TypeScript, Tailwind,
shadcn). The Python code, its tests and the Kaggle workflow must keep working unchanged, and a single
person maintains everything.

## Decision

- The Python package stays at the repository root (`src/sarthllm`, `scripts/`, `configs/`, `tests/`,
  `pyproject.toml`, managed by `uv`).
- The web app lives in `apps/web` and is an **npm workspace** declared in the root `package.json`
  (`workspaces: ["apps/*"]`). Root scripts such as `npm run web:dev` forward to it.
- The two halves share data through generated JSON only: `scripts/build_site_data.py` reads configs
  and `artifacts/` and writes `apps/web/src/data/project.json`. The web app never imports Python
  code, and Python never imports the web app.
- We use `npm`, not pnpm or yarn, to keep one lockfile (`package-lock.json`) and no extra tool to
  install.

## Consequences

- One clone, one PR, one set of docs. Contributors need both `uv` and Node 22+ only if they touch both
  halves.
- Python packaging is unaffected, because `apps/` is outside `src/`.
- The generated `project.json` is a contract. Changing its shape means changing
  `scripts/build_site_data.py` and `apps/web/src/data/types.ts` together.
- No Turborepo/Nx task graph: cross-language tasks are plain scripts. Revisit if a second web app
  appears.

## Alternatives considered

- **Two repositories:** cleaner separation, but the site's data changes whenever a run or config
  changes, and keeping two repos in sync is more work than it is worth for one maintainer.
- **Keep the vanilla `frontend/`:** zero build step, but hand-written SVG charts and DOM code do not
  scale to an interactive architecture explorer.
- **Move Python into `apps/python`:** symmetric layout, but it would move `src/`, break the Kaggle
  clone-and-install flow and rewrite every documented path for no functional gain.
