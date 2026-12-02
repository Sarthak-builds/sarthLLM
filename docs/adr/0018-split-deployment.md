# ADR-0018: Static dashboard on Vercel; the model runs locally

- **Status:** accepted
- **Date:** 2026-12-03

## Context

The dashboard is a static site; the playground needs PyTorch and a 0.5 GB private checkpoint. Vercel
serverless functions and Cloudflare Workers cannot hold that. Hugging Face Docker Spaces, the natural
home next to the weights, require a paid PRO plan. The SFT Editor is also not good enough to publish as a
live feature.

## Decision

- Deploy the built React app to Vercel as static files (`https://sarthllm.vercel.app`).
- Publish a free static Hugging Face Space that links to everything.
- Run the model locally with Docker or `uv run python scripts/serve_frontend.py`. The hosted site's
  playground shows an "API offline" state with those instructions.
- Keep an optional `VITE_API_BASE` build variable and an exact-match CORS allow-list
  (`--cors-origin` / `SARTHLLM_CORS_ORIGIN`) so a hosted model server can be attached later without code changes.

## Consequences

- Free, no card, nothing private is exposed publicly.
- Visitors cannot generate text without running the project; the dashboard carries the results.
- Links live in `scripts/build_site_data.py` and are rendered on every page.

## Alternatives considered

- **Cloudflare Workers:** no PyTorch, about 128 MB memory.
- **HF Docker Space:** works with one command, but needs PRO.
- **Google Cloud Run:** free tier, but needs a card and a cold start loads the weights.
- **Local container behind a Cloudflare Tunnel:** public only while the PC is on.
