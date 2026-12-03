# ADR-0019: Run the model on the maintainer's PC behind a Cloudflare quick tunnel

- **Status:** accepted (extends [ADR-0018](0018-split-deployment.md))
- **Date:** 2026-12-03

## Context

The dashboard is static on Vercel; the model cannot run there. Always-on hosting for a PyTorch model needs
either a paid plan (Hugging Face Docker Spaces) or a credit card (Cloud Run, Oracle). The goal is a free way
for people to try the playground, with the site being honest about when it is available.

## Decision

- Run the existing Docker image on the maintainer's PC. `scripts/go_live.py` starts it, opens a Cloudflare
  **quick tunnel** (free, no account) and publishes the tunnel address to `api.json` in the project's Hugging
  Face Space.
- The site resolves the API at runtime (`apps/web/src/lib/apiBase.ts`): same origin on localhost, a fixed
  `VITE_API_BASE` if set, otherwise the address in `api.json`. A header pill and the Playground page show
  **Model online / offline** from a periodic `/api/health` check, not from the file, so a crash cannot leave a
  stale "online".
- The server allows only the dashboard's origin through CORS (`SARTHLLM_CORS_ORIGIN`, exact match).
- Going offline (Ctrl+C) publishes `{"url": null}` and stops the tunnel and container.

## Consequences

- Free, no card, no third party holds the weights. The model is available only while the PC runs the script.
- The address changes each session, hence the registry file rather than a build-time variable. The registry is a
  public file in a repo the maintainer controls; the site accepts only an `https` URL from it and keeps just its
  origin.
- Anyone with the address can use the CPU while live; caps and a generation lock limit the impact.
- Quick tunnels have no SLA. If a stable public playground is ever needed, move the same image to a host with a
  fixed address (see the alternatives).

## Alternatives considered

- **HF Docker Space:** simplest, needs a PRO plan.
- **Google Cloud Run / Oracle Always Free:** always on, but need a card and more setup.
- **Named Cloudflare tunnel:** fixed address, but needs a Cloudflare account and a domain.
- **Build the tunnel address into the Vercel build:** breaks every session and needs a redeploy each time.
