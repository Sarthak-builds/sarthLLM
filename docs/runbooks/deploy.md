# Runbook: publish the dashboard (Vercel) and the project page (Hugging Face)

| Where | What | Model/playground |
|---|---|---|
| Vercel (static) | the React dashboard from `apps/web/dist` | no: shows "API offline" |
| Hugging Face static Space | a landing page with the links | no |
| Your machine (Docker or `uv run`) | dashboard + `/api/*` + the model | yes, see [Docker](docker.md) |

The model needs PyTorch and a 0.5 GB private checkpoint. Vercel's serverless functions and Cloudflare
Workers cannot hold that, and Hugging Face Docker Spaces need a PRO plan. See
[ADR-0018](../adr/0018-split-deployment.md).

## Vercel

```bash
npm run web:build
cp apps/web/vercel.json apps/web/dist/vercel.json      # SPA rewrite for client-side routes
cd apps/web/dist && npx vercel deploy --prod --yes --name sarthllm --token "$VERCEL_TOKEN"
```

Create the token at vercel.com/account/tokens and keep it out of the repo. To point the hosted
playground at a model server you run somewhere, build with `VITE_API_BASE=https://your-host` and start
that server with `--cors-origin https://sarthllm.vercel.app` (or `SARTHLLM_CORS_ORIGIN`); leave it unset
otherwise.

## Hugging Face Space (static)

```bash
uv run python scripts/deploy_space.py --space Sarthakhq/sarthllm   # needs HF_TOKEN (write)
```

## Playground availability

The site header and the Playground page show whether the model is reachable. To make it reachable from your PC,
use [go live](go-live.md) (Docker + a free Cloudflare quick tunnel).

## If you later want an always-on playground

Any host that runs the Docker image works: a Hugging Face Docker Space (PRO), Google Cloud Run, or a
local container exposed with a tunnel. Build the site with `VITE_API_BASE` set to its URL and allow the
site origin with `--cors-origin`.

## Links shown on the site

`scripts/build_site_data.py` writes the GitHub, Hugging Face and live-site links into `project.json`.
The site shows them on the Overview page and in every page footer. Edit them there and rerun the script.
