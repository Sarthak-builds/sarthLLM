# Runbook: put the playground online from your PC

The hosted dashboard (<https://sarthllm.vercel.app>) cannot run the model. Instead, your PC runs it and a
free Cloudflare quick tunnel makes it reachable. While you are live, the dashboard header shows
**Model online** and the Playground works for everyone; when you stop, it shows **Model offline**.

```
visitor -> sarthllm.vercel.app -> reads api.json (HF Space) -> https://<random>.trycloudflare.com
                                                                   -> cloudflared on your PC -> Docker :8000
```

## One-time setup

1. Docker Desktop installed and running.
2. `cloudflared`:
   - Windows: `winget install --id Cloudflare.cloudflared` (reopen the terminal afterwards)
   - macOS: `brew install cloudflared`; Linux: see Cloudflare's install docs.
3. `HF_TOKEN` with **write** access in your shell or `.env` (it publishes `api.json` to the Space).
4. The base checkpoint at `artifacts/runs/pretrain2/best.pt` (or `HF_TOKEN` access to the runs repo, so the
   container downloads it on the first request).
5. `uv sync --extra dev` once.

## Go live

```bash
uv run python scripts/go_live.py
```

The script builds and starts the container, opens the tunnel, checks that the tunnel answers, publishes the
tunnel address to `api.json` on the Space, and prints `ONLINE: https://....trycloudflare.com`. Leave the
window open. The first generation request is slow because the model loads.

Stop with **Ctrl+C**: it publishes "offline", closes the tunnel and stops the container. If the window was
killed or the PC crashed, the site simply shows offline once the tunnel is gone (it checks the server, not
the file), but you can tidy the file with:

```bash
uv run python scripts/go_live.py --mark-offline
```

Options: `--no-docker` (run `serve_frontend.py` directly), `--keep-server` (leave the container up on exit),
`--port`, `--space`, `--cors`.

## How the site knows

- `api.json` on the Space is `{"url": "https://...trycloudflare.com", "updated": "..."}` or `{"url": null}`.
- The site reads it from `https://huggingface.co/spaces/Sarthakhq/sarthllm/raw/main/api.json` (served with
  CORS), then calls `<url>/api/health` every 20 seconds. Reachable means online; anything else means offline.
- On localhost, in Docker and on the local server the site uses the same origin and ignores the file.
- The server accepts calls from `https://sarthllm.vercel.app` only (`SARTHLLM_CORS_ORIGIN`, exact match).

## Things to know

- The quick-tunnel address changes every session, and the tunnel has no uptime guarantee. It is for demos, not
  production.
- Anyone with the address can call `/api/generate` while you are live. Inputs and output length are capped and
  one generation runs at a time, but it uses your CPU. Stop when you are done.
- Nothing private is exposed: the weights stay on your machine, and `HF_TOKEN` stays in your environment (the
  container only receives it to download the base model).
- A tunnel with a fixed address needs a Cloudflare account and a domain you own; not required here.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Docker is not running` | Start Docker Desktop, or use `--no-docker`. |
| `cloudflared not found` | It is not installed: `winget install --id Cloudflare.cloudflared`. (The script also looks in the default install folders, so a terminal opened before the install is fine.) |
| Stuck at "waiting for the local server" | Run `docker compose logs app`; the first build downloads PyTorch. |
| Site says offline while the script says ONLINE | Wait a few seconds and reload (the site caches the address for 20 s). Check the address opens `/api/health` in a browser. |
| Playground request fails with a CORS error | You changed the site's domain; pass `--cors https://your-domain`. |

See [ADR-0019](../adr/0019-local-model-behind-a-tunnel.md).
