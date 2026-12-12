# Getting started: run your own copy

Everything here works on Windows, macOS and Linux. Commands are for a Unix-style shell; on Windows use
Git Bash or PowerShell (the commands are the same).

## Live links

| What | Link |
|---|---|
| Dashboard (static, always on) | <https://sarthllm.vercel.app> |
| Project page on Hugging Face | <https://huggingface.co/spaces/Sarthakhq/sarthllm> |
| Source code | <https://github.com/Sarthak-builds/sarthLLM> |
| Pretraining runs (private) | <https://huggingface.co/Sarthakhq/sarthllm-runs> (run 1), <https://huggingface.co/Sarthakhq/sarthllm-pretrain2-runs> (run 2, the current base) |
| SFT runs (private) | <https://huggingface.co/Sarthakhq/sarthllm-sft-runs> |
| Dataset (private) | <https://huggingface.co/datasets/Sarthakhq/sarthllm-fineweb-edu-1b> |

The hosted dashboard's header shows **Model online / offline**. The model needs PyTorch and a 0.5 GB checkpoint,
so it runs on the maintainer's PC behind a free tunnel during live sessions
([how](runbooks/go-live.md)). To run your own, see below; to put *your* copy online for others, see
[Path D](#path-d-put-your-copy-online-from-your-pc).

## What you need

| Tool | Version | Needed for |
|---|---|---|
| Git | any | cloning |
| [uv](https://docs.astral.sh/uv/) | recent | the Python environment |
| Python | 3.10+ (CI uses 3.11) | uv installs it for you |
| Node.js + npm | 22+ | the website |
| Docker | optional | running the site and playground without Python or Node |
| A GPU | optional | training only (the free Kaggle T4 works) |

## Path A: just see the site (5 minutes, no weights)

```bash
git clone https://github.com/Sarthak-builds/sarthLLM.git
cd sarthLLM
npm ci
npm run web:dev                      # http://localhost:5173
```

The site reads `apps/web/src/data/project.json`, which is committed, so no training data or weights are
needed. The playground page will say "API offline".

## Path B: Docker (no Python or Node on your machine)

```bash
git clone https://github.com/Sarthak-builds/sarthLLM.git
cd sarthLLM
docker compose up --build            # http://localhost:8000
```

Open <http://localhost:8000> for the dashboard and <http://localhost:8000/playground> for the
playground. The image contains the site and the server but **no weights**. To generate text, put a
base-model checkpoint at `artifacts/runs/pretrain2/best.pt` (see "Weights" below); compose mounts
`./artifacts` read-only. Details: [Docker runbook](runbooks/docker.md).

```bash
docker compose up --build -d         # run in the background
docker compose logs -f app           # watch the server and which weights loaded
docker compose ps                    # STATUS should become "healthy"
docker compose down                  # stop
docker build -t sarthllm .           # build the image only
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -e HF_TOKEN sarthllm
```

## Path C: full development setup

```bash
git clone https://github.com/Sarthak-builds/sarthLLM.git
cd sarthLLM
cp .env.example .env                 # then fill in the values you need (see below)
uv sync --extra dev                  # Python environment
npm ci                               # web dependencies
uv run pytest --cov                  # tests, 90% coverage floor
uv run ruff check . && uv run ruff format --check .
npm run web:typecheck && npm run web:test
```

`make setup`, `make lint`, `make test`, `make web-test`, `make e2e` and `make ci` wrap these. Install
the git hooks once with `uv run pre-commit install` (ruff, ruff-format, gitleaks).

Run the site with its local API:

```bash
uv run python scripts/build_site_data.py     # artifacts + configs -> apps/web/src/data/project.json
npm run web:build                            # builds apps/web/dist
uv run python scripts/serve_frontend.py      # http://127.0.0.1:8000 (site + /api)
```

For frontend work, run `npm run web:dev` (port 5173, proxies `/api` to port 8000) next to the server.

## Path D: put your copy online from your PC

See the [go-live runbook](runbooks/go-live.md). In short: install Docker and `cloudflared`, set a write-scope
`HF_TOKEN`, point `--space` at a Hugging Face Space you own, then:

```bash
uv run python scripts/go_live.py        # Ctrl+C to go offline
```

For your own deployment, change `REGISTRY_URL` in `apps/web/src/lib/apiBase.ts` to your Space's `api.json`.

## Environment variables

Copy `.env.example` to `.env` (gitignored). Never commit real values ([SECURITY.md](../SECURITY.md)).

| Variable | Needed for |
|---|---|
| `HF_TOKEN` | pulling and pushing checkpoints and shards on the Hugging Face Hub; publishing the Space |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | `scripts/kaggle_run.py` (training on Kaggle) |
| `SARTHLLM_CORS_ORIGIN` | optional: origins allowed to call the API from another site |
| `VITE_API_BASE` | optional, at web build time: URL of a model server for a hosted playground |

## Weights

The trained checkpoints are in private Hugging Face repos, so a fresh clone cannot download them. You
have three options:

1. **Train your own** (recommended; it is the point of the project). The free Kaggle T4 needs about
   14 hours across two sessions for the base model: follow the [Kaggle runbook](runbooks/kaggle.md).
   `scripts/kaggle_run.py pull pretrain` then puts `best.pt` in `artifacts/runs/pretrain/` (run 1; `pull pretrain2` fills `pretrain2/`, the current base).
2. **Use your own Hub repo.** Set `hf_runs_repo` in `configs/train.yaml` to a repo you control, set
   `HF_TOKEN`, and the server downloads `best.pt` from it on the first request.
3. **Do a short local run** to produce a (weak) checkpoint on CPU or a small GPU:
   `python -m sarthllm.train.pretrain --config configs/train.yaml --set max_steps=20 micro_batch_size=2`
   (it needs the data shards from the Data commands in [commands.md](commands.md)).

The Editor (SFT) needs `artifacts/runs/sft2/best.pt`. It is an experimental, weak result (worse than copying the input; the server returns your input unchanged when a draft looks unreliable)
([details](instruction_tuning.md)).

## Verify your setup

```bash
uv run pytest -q                                   # all green
curl http://127.0.0.1:8000/api/health              # {"ok": true, ...} once the server runs
```

Full command list: [commands.md](commands.md).
