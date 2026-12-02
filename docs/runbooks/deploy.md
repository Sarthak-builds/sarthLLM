# Runbook: deploy the dashboard (Vercel) and the full app (Hugging Face Space)

Two deployments, one codebase:

| Where | What it serves | Playground |
|---|---|---|
| Vercel (static) | the React dashboard from `apps/web/dist` | calls the Space API (`VITE_API_BASE`) |
| Hugging Face Space (Docker) | dashboard + `/api/*` + the model, CPU | local, same origin |

Vercel cannot run the model (PyTorch plus a 0.5 GB checkpoint exceed serverless limits), so the Vercel
site calls the Space for generation. The Space allows that one origin via CORS.

## 1. Hugging Face Space

```bash
# HF_TOKEN in your shell or .env (write scope)
uv run python scripts/deploy_space.py --space Sarthakhq/sarthllm --cors https://sarthllm.vercel.app
```

The script creates the Docker Space if needed, sets the `HF_TOKEN` secret (so the container can download
the private base checkpoint) and the `SARTHLLM_CORS_ORIGIN` variable, and uploads only the files the
Dockerfile needs. The Space builds the image (about 10 minutes the first time). The first generation
request downloads the weights, so it is slow; later ones are fast.

Use a **read-only** token for the Space secret if you can: the container only needs to download. The
script uses whatever `HF_TOKEN` is in your environment.

The Editor (SFT) weights are not on the Space, so Editor mode reports "weights not loaded" there. That
is intended: the Editor is not good enough to show as a feature yet.

The free CPU Space sleeps after inactivity; the playground shows "API offline" until it wakes.

## 2. Vercel

```bash
VITE_API_BASE=https://sarthakhq-sarthllm.hf.space npm run web:build
cp apps/web/vercel.json apps/web/dist/vercel.json      # SPA rewrite for client-side routes
npx vercel deploy apps/web/dist --prod --yes --name sarthllm --token "$VERCEL_TOKEN"
```

`VITE_API_BASE` is baked into the bundle at build time. Leave it unset for same-origin deployments
(local server, Docker, the Space). Connecting the GitHub repo to a Vercel project (root directory
`apps/web`, env var `VITE_API_BASE`) gives automatic deploys on push; the commands above are the manual
equivalent.

## 3. Check

```bash
curl https://sarthakhq-sarthllm.hf.space/api/health
curl -I https://sarthllm.vercel.app/playground       # 200, not 404 (rewrite works)
```

Open the Vercel site, go to Playground and generate. If it says "API offline", wake the Space first
by opening its URL.

## Links shown on the site

`scripts/build_site_data.py` writes the GitHub, Hugging Face (runs, SFT runs, dataset, Space), live app
and live site links into `project.json`; the site renders them on the Overview page and in the footer of
every page. Change them there, then rerun the script.
