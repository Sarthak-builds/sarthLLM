# Command reference

All commands run from the repository root. `uv run` uses the project environment; replace it with
`python` if you activated `.venv` yourself.

## Setup and quality

| Command | What it does |
|---|---|
| `uv sync --extra dev` | install Python dependencies (including pytest, ruff, pre-commit) |
| `npm ci` | install web dependencies from the lockfile |
| `uv run pytest -q` | run the Python tests |
| `uv run pytest --cov` | tests plus coverage; fails under 90% |
| `uv run ruff check .` / `uv run ruff check --fix .` | lint / auto-fix |
| `uv run ruff format .` / `uv run ruff format --check .` | format / check formatting |
| `uv run pre-commit install` | install the git hooks |
| `npm run web:lint` | oxlint |
| `npm run web:typecheck` | `tsc -b` |
| `npm run web:test` | Vitest unit tests |
| `npm run web:e2e` | Playwright tests (run `npx playwright install chromium` once) |
| `make setup`, `lint`, `fmt`, `test`, `web-test`, `e2e`, `ci` | shortcuts for the above; `make ci` runs everything |

## Website and server

| Command | What it does |
|---|---|
| `uv run python scripts/build_site_data.py` | regenerate `apps/web/src/data/project.json` from artifacts and configs |
| `npm run web:dev` | dev server on :5173 (proxies `/api` to :8000) |
| `npm run web:build` | production build into `apps/web/dist` |
| `uv run python scripts/serve_frontend.py` | serve the built site plus the generation API on :8000 |
| `uv run python scripts/serve_frontend.py --port 9000 --weights PATH --sft-weights PATH` | other port or checkpoints |
| `uv run python scripts/serve_frontend.py --cors-origin https://your-site` | allow another origin (also `SARTHLLM_CORS_ORIGIN`) |

## Docker

| Command | What it does |
|---|---|
| `docker compose up --build` | build and run on :8000 (`make docker-run`) |
| `docker compose up -d` / `docker compose down` | run in the background / stop |
| `docker compose logs -f app` | follow the logs |
| `docker build -t sarthllm .` | build the image (`make docker-build`) |
| `docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -e HF_TOKEN sarthllm` | run without compose |

## Data

| Command | What it does |
|---|---|
| `uv run python -m sarthllm.data.pipeline.download_raw --config configs/data.yaml` | download FineWeb-Edu parquet |
| `uv run python -m sarthllm.data.pipeline.build_shards --config configs/data.yaml` | tokenize into uint16 shards (resumable) |
| `uv run python scripts/check_raw.py`, `uv run python scripts/check_loader.py` | sanity checks on the raw data and the loader |

## Train and evaluate

| Command | What it does |
|---|---|
| `python -m sarthllm.train.pretrain --config configs/train.yaml` | pretrain (resumes automatically) |
| `python -m sarthllm.train.pretrain --config configs/train.yaml --set max_steps=20 micro_batch_size=2` | override config values, e.g. a smoke run |
| `python -m sarthllm.train.pretrain --config configs/train_continue.yaml` | continued pretraining: warm start from run 1 on the unseen shards |
| `uv run python scripts/evaluate.py --weights artifacts/runs/pretrain2/best.pt --test-windows 200 --hellaswag-limit 500` | held-out loss and HellaSwag |
| `uv run python scripts/sample.py --weights artifacts/runs/pretrain2/best.pt --output artifacts/eval/samples.json` | sample generations |
| `uv run python scripts/check_run.py` | training progress from the maintainer's Hub runs repo (edit `REPO` for yours) |

## Instruction tuning (the Editor)

| Command | What it does |
|---|---|
| `uv run python -m sarthllm.sft.build_data --config configs/sft.yaml` | build the synthetic cleanup dataset |
| `uv run python -m sarthllm.sft.train --config configs/sft.yaml` | fine-tune (resumable) |
| `uv run python scripts/evaluate_sft.py --limit 50` | evaluate (options: `--batch-size`, `--weights`, `--output`) |

## Kaggle (free GPU)

| Command | What it does |
|---|---|
| `uv run python scripts/kaggle_run.py --dry-run push sft` | show what would run |
| `uv run python scripts/kaggle_run.py push pretrain` | render and push a kernel (`pretrain`, `pretrain2`, `sft` or `eval`) |
| `uv run python scripts/kaggle_run.py status` | status of the kernels |
| `uv run python scripts/kaggle_run.py pull sft` | download outputs into `artifacts/` |

Needs `KAGGLE_USERNAME`, `KAGGLE_KEY` and `pip install kaggle`; attach `HF_TOKEN` as a Kaggle secret in
each notebook ([runbook](runbooks/kaggle.md)).

## Go live (Docker + Cloudflare tunnel)

| Command | What it does |
|---|---|
| `uv run python scripts/go_live.py` | start the container, open a tunnel, publish the address; Ctrl+C goes offline |
| `uv run python scripts/go_live.py --no-docker` | run the server with Python instead of Docker |
| `uv run python scripts/go_live.py --mark-offline` | only publish the "offline" marker |
| `winget install --id Cloudflare.cloudflared` | install the tunnel client (Windows; `brew install cloudflared` on macOS) |

See [runbooks/go-live.md](runbooks/go-live.md).

## Publish

| Command | What it does |
|---|---|
| `npm run web:build && cp apps/web/vercel.json apps/web/dist/` | build the site for Vercel |
| `cd apps/web/dist && npx vercel deploy --prod --yes --name sarthllm --token "$VERCEL_TOKEN"` | deploy to Vercel |
| `uv run python scripts/deploy_space.py --space USER/NAME` | publish the static Hugging Face Space page |

See [runbooks/deploy.md](runbooks/deploy.md).
