# ADR-0014: Web app: Vite + React + TypeScript + Tailwind v4 + shadcn, fed by generated JSON

- **Status:** accepted
- **Date:** 2026-11-30

## Context

The first dashboard was dependency-free HTML, CSS and JavaScript. We now want an interactive
architecture explorer with separate pages for the pipeline, the model, data, training, evaluation and
a playground, with typed data and component tests.

## Decision

- `apps/web` uses **Vite, React 19, TypeScript, Tailwind CSS v4 and shadcn/ui**, with client-side
  routes `/`, `/architecture`, `/architecture/model`, `/data`, `/training`, `/evaluation` and
  `/playground`.
- The app is a **static site** driven by one generated file, `apps/web/src/data/project.json`, built
  by `scripts/build_site_data.py` from `configs/` and `artifacts/` and typed in
  `apps/web/src/data/types.ts`. The site therefore never contains hand-copied numbers.
- The playground is optional: it calls the local `POST /api/generate` endpoint served by
  `scripts/serve_frontend.py` and is not needed for any other page.
- Model weights are never shipped to the browser.

## Consequences

- The site can be hosted on any static host, and its numbers change only when artifacts change.
- A Node toolchain (22+) is required for web work; Python contributors can ignore it.
- `project.json` is checked in so the site builds without running Python; it must be regenerated
  after new runs or evaluations.
- The live generation feature needs a local process and weights, so a hosted demo is out of scope.

## Alternatives considered

- **Keep vanilla HTML/JS:** no build step, but charts and interactivity do not scale.
- **Next.js or another SSR framework:** no server-side needs; adds hosting constraints.
- **Python-rendered dashboards (Streamlit, Gradio):** quick, but not an inspectable, themeable
  architecture explorer, and they tie the UI to the Python environment.
- **Hosted inference API:** costs money and secrets handling for a hobby project.
