# SarthLLM frontend

A dependency-free dashboard for the project: architecture, data pipeline, loss/LR/throughput charts,
standard evaluation results, qualitative samples, the SFT pipeline, and a live generation playground.

## Run

```bash
uv run python scripts/build_site_data.py   # configs + artifacts -> data/project.js|json
uv run python scripts/serve_frontend.py    # http://127.0.0.1:8000
```

The page also opens as a static file (it falls back to the generated `data/project.js`), but the
playground needs the server because it calls `POST /api/generate`.

## Live API

```
GET  /api/health
GET  /api/project
POST /api/generate
{"prompt": "The capital of France is", "max_new_tokens": 20, "temperature": 0.8, "top_k": 50}
```

The server loads `artifacts/runs/pretrain/best.pt` when present; otherwise it downloads `best.pt`
from the private runs repo. On CPU, generation is slow by design: keep the token budget small.

## Files

- `index.html` — page shell and section content.
- `styles.css` — dark responsive theme.
- `app.js` — data rendering, hand-drawn SVG charts, copy buttons, playground client.
- `data/project.js|json` — generated; never edit by hand.
