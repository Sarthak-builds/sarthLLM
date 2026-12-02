# ADR-0018: Static dashboard on Vercel, model API on a Hugging Face Space

- **Status:** accepted
- **Date:** 2026-12-03

## Context

The dashboard is a static site; the playground needs PyTorch and a 0.5 GB private checkpoint. Vercel's
serverless functions cannot hold that, and a Python server on Vercel would lose the model on every cold
start.

## Decision

- Deploy the built React app to Vercel as static files.
- Deploy the existing Docker image to a Hugging Face Docker Space (free CPU, next to the weights). It serves
  the same dashboard and the API.
- The Vercel build sets `VITE_API_BASE` to the Space URL; the Space allows the Vercel origin through
  `SARTHLLM_CORS_ORIGIN` (an exact-match allow-list, not `*`).
- Private weights stay private: the Space holds an `HF_TOKEN` secret and downloads the base model on first
  use. The Editor weights are not deployed.

## Consequences

- Two URLs to keep in sync; the links live in `scripts/build_site_data.py`.
- The free Space sleeps and generates slowly on CPU; the playground shows an "API offline" state.
- Anyone with the Space URL can call `/api/generate` (CPU cost only, input and token caps apply).
- A write-scope token in the Space secret is more than needed; prefer a read-only one.

## Alternatives considered

- **Everything on Vercel:** cannot run the model.
- **Everything on the Space:** works, but the Vercel dashboard is faster and survives the Space sleeping.
- **Render/Fly/Railway:** small free tiers, weights not colocated with the Hub.
