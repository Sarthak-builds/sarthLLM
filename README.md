<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="apps/web/public/logo-dark.svg">
    <img src="apps/web/public/logo.svg" alt="SarthLLM" height="64">
  </picture>
</p>

# SarthLLM

[![CI](https://github.com/Sarthak-builds/sarthLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Sarthak-builds/sarthLLM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![Node](https://img.shields.io/badge/node-22%2B-5fa04e)
![License](https://img.shields.io/badge/license-MIT-blue)
![Parameters](https://img.shields.io/badge/parameters-124%2C439%2C808-818cf8)
![Base model](https://img.shields.io/badge/base%20model-run--001%20complete-5eead4)
![Editor](https://img.shields.io/badge/SFT%20editor-trained%2C%20not%20working%20yet-f59e0b)

SarthLLM is a 124-million-parameter GPT-2-style language model built from scratch in PyTorch and
pretrained on 495M tokens of FineWeb-Edu on a single free Kaggle T4. Every stage lives in this
repository and is explained: tokenization and sharding, the model, a resumable fp16 training loop,
standard evaluation, an instruction-tuning pipeline for a text-cleanup editor, and an interactive
architecture website. It is deliberately small and inspectable, and honest about what a 124M model
can and cannot do.

## Live links

| | |
|---|---|
| Dashboard (static) | <https://sarthllm.vercel.app> |
| Project page on Hugging Face | <https://huggingface.co/spaces/Sarthakhq/sarthllm> |
| Source code | <https://github.com/Sarthak-builds/sarthLLM> |
| Playground | on <https://sarthllm.vercel.app/playground> whenever the header says **Model online** (the model runs on the maintainer's PC through a tunnel); or run your own: `docker compose up --build`, then <http://localhost:8000/playground> |

The hosted dashboard shows the architecture, data, training and evaluation results, and its header shows
whether the model is **online or offline**. The model needs PyTorch and a 0.5 GB checkpoint, so it runs on the
maintainer's PC behind a free Cloudflare tunnel during live sessions
([how](docs/runbooks/go-live.md), [why](docs/adr/0019-local-model-behind-a-tunnel.md)). You can also
[run your own copy](docs/getting-started.md).

## Results at a glance

| Metric | Value |
|---|---|
| Parameters | 124,439,808 (12 layers, 12 heads, 768 dims, 1,024 context) |
| Data | FineWeb-Edu `sample-10BT`: 1,003,832,771 tokens in 10 `uint16` shards; 500M-token budget |
| Training | two runs: 1,888 steps (495M tokens), then 1,907 more on 500M unseen tokens = **995M tokens**, one pass each |
| Final test loss (in-run, 20 batches) | run 1 3.852, run 2 **3.592** (perplexity 47.1 to **36.3**) |
| Held-out loss (standalone, 200 test windows) | run 1 3.891 / ppl 48.9, run 2 **3.628 / ppl 37.6** |
| HellaSwag `acc` / `acc_norm` | run 2 **32.0% / 30.6%**, standard error about 2 points, 500 examples (random = 25%); run 1 was 31.0% / 31.2%, so no measurable change |
| Throughput / hardware | about 9,000 tokens/s, one Tesla T4 (16 GB), about 14.5 h (run 1) + 16 h (run 2), two Kaggle sessions each |
| Instruction-tuned Editor | fine-tuned from the run-2 base on Kaggle (best val loss 0.713 at step 1,050; the run overfits after that). **Still does not beat copying the input:** on 200 test examples its CER is 0.385 (0.089 with the playground's safety check) against 0.033 for copying, down from 0.431 with the run-1 base |

`acc_norm` is the per-token average variant; the evaluator now also reports a byte-normalised
`acc_norm_bytes` (comparable with published numbers), but run-001 predates it.

Standalone numbers were measured on a CPU-sized subset (200 of 4,882 test windows, 500 of 10,042
HellaSwag examples) and are labelled as such. Sources: `artifacts/eval/base_results.json` (run 1) and `artifacts/eval/base_results_pretrain2.json` (run 2); how run 2 was done: [continued pretraining](docs/runbooks/continued-pretraining.md), [ADR-0020](docs/adr/0020-continued-pretraining-and-editor-guard.md).

The model learned English structure and style, not reliable facts. Greedy decoding loops; sampled
output is grammatical and topical but can be confidently wrong. That is expected at about 4 tokens
per parameter.

## Architecture

```mermaid
flowchart LR
  FW["FineWeb-Edu<br/>parquet"] --> SH[("uint16 shards<br/>+ meta.json")]
  SH -->|push| HFD[("HF dataset repo")]
  HFD -->|pull| TR["Pretrain on Kaggle T4<br/>fp16, AdamW"]
  TR --> CK[("Checkpoints<br/>+ best.pt")]
  CK <-->|resume| HFR[("HF runs repo")]
  CK --> EV["Evaluate<br/>loss, HellaSwag, samples"]
  CK -->|"warm start"| SFT["SFT: text-cleanup Editor"]
  EV --> SD["build_site_data.py"]
  SD --> WEB["apps/web<br/>architecture site"]
  CK --> SRV["serve_frontend.py"]
  SRV -.->|playground| WEB
```

More detail: [`docs/architecture.md`](docs/architecture.md), and the interactive version in the web
app (`/architecture`, `/architecture/model`).

## Quickstart

Full guide with all three setups, environment variables and weights:
**[`docs/getting-started.md`](docs/getting-started.md)**. Every command: **[`docs/commands.md`](docs/commands.md)**.

You need Git, [`uv`](https://docs.astral.sh/uv/) (Python 3.10+) and Node 22+, or just Docker.

```bash
git clone https://github.com/Sarthak-builds/sarthLLM.git && cd sarthLLM

# A. See the website (no Python, no weights)
npm ci && npm run web:dev                    # http://localhost:5173

# B. Docker: site + playground server
docker compose up --build                    # http://localhost:8000

# C. Develop: tests, lint, local server
cp .env.example .env                         # fill in HF_TOKEN etc. as needed
uv sync --extra dev
uv run pytest --cov                          # 90% coverage floor
uv run ruff check . && uv run ruff format --check .
npm run web:typecheck && npm run web:test
uv run python scripts/build_site_data.py     # artifacts + configs -> apps/web/src/data/project.json
npm run web:build
uv run python scripts/serve_frontend.py      # http://127.0.0.1:8000 (site + /api)
```

**Weights.** The trained checkpoints are in private Hugging Face repos, so a fresh clone has none.
The site works without them; the playground needs `artifacts/runs/pretrain2/best.pt`. Train your own
on the free Kaggle GPU ([runbook](docs/runbooks/kaggle.md)) or point `hf_runs_repo` in
`configs/train.yaml` at your own Hub repo. The server loads local weights first, then falls back to
the Hub (needs `HF_TOKEN`).

Other web commands: `npm run web:build`, `web:test`, `web:lint`, `web:typecheck`, `web:e2e`.
`make ci` runs the whole check suite. More: [Docker runbook](docs/runbooks/docker.md),
[ADR-0017](docs/adr/0017-docker-and-ci-quality-gates.md), [deploy runbook](docs/runbooks/deploy.md).

### Data

```bash
uv run python -m sarthllm.data.pipeline.download_raw --config configs/data.yaml
uv run python -m sarthllm.data.pipeline.build_shards --config configs/data.yaml
uv run python scripts/check_raw.py
uv run python scripts/check_loader.py
```

### Train

Pretraining needs a GPU and an `HF_TOKEN` (set in `.env` or the environment; see
[`SECURITY.md`](SECURITY.md)).

```bash
python -m sarthllm.train.pretrain --config configs/train.yaml
# short smoke run:
python -m sarthllm.train.pretrain --config configs/train.yaml --set max_steps=20 micro_batch_size=2
# continue on the unseen shards (warm start from run 1; this is how the current base was trained):
python -m sarthllm.train.pretrain --config configs/train_continue.yaml
```

Training resumes automatically from the newest checkpoint in `out_dir` or the Hub runs repo and
stops cleanly at `max_runtime_minutes` so a new session can continue
([ADR-0009](docs/adr/0009-checkpoints-hub-sync-and-resume.md)).

**Training on Kaggle:** the free-GPU workflow (pretraining and SFT, launched from a thin notebook at
a pinned tag) is described in the [Kaggle runbook](docs/runbooks/kaggle.md) and
[ADR-0013](docs/adr/0013-thin-notebook-pinned-tag.md). Required variables are `HF_TOKEN`,
`KAGGLE_USERNAME` and `KAGGLE_KEY`; copy `.env.example` to `.env` and fill them in locally.

### Evaluate and sample

```bash
uv run python scripts/evaluate.py --weights artifacts/runs/pretrain2/best.pt \
  --test-windows 200 --hellaswag-limit 500
uv run python scripts/sample.py --weights artifacts/runs/pretrain2/best.pt \
  --output artifacts/eval/samples.json
```

For the full benchmark (4,882 windows, 10,042 HellaSwag examples) pass `--test-windows 0
--hellaswag-limit 0` on a GPU. See [`docs/evaluation_review.md`](docs/evaluation_review.md).

### Instruction tuning (the "Editor")

```bash
uv run python -m sarthllm.sft.build_data --config configs/sft.yaml
uv run python -m sarthllm.sft.train --config configs/sft.yaml
uv run python scripts/evaluate_sft.py --limit 50 --cached   # --cached: KV-cache decoding, much faster on CPU
```

The task is multi-task text cleanup: punctuation, typos, spacing, combined noise, and identity
examples that teach the model not to over-edit. Loss is computed on response tokens only. The full
run finished on Kaggle twice (from the run-1 base and from the run-2 base). The better base helps:
on 200 test examples the CER fell from 0.431 to 0.385 and exact match rose from 1% to 5.5%, but the
Editor is still **worse than copying the input** (CER 0.033), and 38% of its outputs fail. The
playground therefore returns your input unchanged when a draft looks unreliable
([ADR-0020](docs/adr/0020-continued-pretraining-and-editor-guard.md)), which brings the CER to 0.089.
A decode-length bug that made every output look like a failure was found and fixed earlier; the
remaining gap is the model itself (a small base that is weak at exact copying).
Design: [`docs/instruction_tuning.md`](docs/instruction_tuning.md).

## Project layout

```
configs/        data, pretraining and SFT settings (single source of truth)
src/sarthllm/   the Python package: data, model, train, eval, sft
scripts/        standalone commands: evaluate, sample, serve, build_site_data, checks
tests/          pytest suite using tiny synthetic shards
apps/web/       Vite + React + TypeScript + Tailwind v4 + shadcn architecture site
docs/           architecture, ADRs, runbooks, results, SFT design
artifacts/      generated data, runs and eval outputs (gitignored except eval JSON)
.claude/skills/ project agent skills
```

The annotated tree is in [`docs/project-structure.md`](docs/project-structure.md).

## Documentation

| Start here | |
|---|---|
| [`docs/getting-started.md`](docs/getting-started.md) | Run your own copy: setups, env vars, weights |
| [`docs/commands.md`](docs/commands.md) | Every command in one place |
| [`docs/README.md`](docs/README.md) | Documentation index |
| [`docs/architecture.md`](docs/architecture.md) | System diagram and how each part works |
| [`docs/adr/`](docs/adr/README.md) | Why it is built this way: 19 decision records |
| [`GLOSSARY.md`](GLOSSARY.md) | The project's vocabulary |
| [`docs/metadata.md`](docs/metadata.md) | Settings, logs and results of run-001 |
| [`docs/evaluation_review.md`](docs/evaluation_review.md) | Critical review of the evaluation |
| [`docs/instruction_tuning.md`](docs/instruction_tuning.md) | SFT design and first results |
| [`docs/runbooks/`](docs/runbooks/README.md) | Operational procedures: Kaggle, Docker, deploy, go live |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md) | Workflow and secrets policy |

## Links

Built by Sarthak: [portfolio](https://sarthakbuilds.in), [GitHub](https://github.com/Sarthak-builds), [Twitter / X](https://x.com/sarthakhq).

- Dashboard: <https://sarthllm.vercel.app>
- Project page: <https://huggingface.co/spaces/Sarthakhq/sarthllm>
- Source code: [Sarthak-builds/sarthLLM](https://github.com/Sarthak-builds/sarthLLM)
- Checkpoints, `best.pt` and `metrics.jsonl`: [Sarthakhq/sarthllm-runs](https://huggingface.co/Sarthakhq/sarthllm-runs) (run 1) and [Sarthakhq/sarthllm-pretrain2-runs](https://huggingface.co/Sarthakhq/sarthllm-pretrain2-runs) (run 2), both private
- SFT checkpoints and metrics: [Sarthakhq/sarthllm-sft-runs](https://huggingface.co/Sarthakhq/sarthllm-sft-runs) (private)
- Tokenized dataset: [Sarthakhq/sarthllm-fineweb-edu-1b](https://huggingface.co/datasets/Sarthakhq/sarthllm-fineweb-edu-1b) (private)

The Hugging Face repositories are private for now, so those links need access. The dataset can be
rebuilt from public FineWeb-Edu with the data commands above. A public model card and release are
planned.

## Known limits

- About 8 tokens per parameter (995M tokens) is still well below the roughly 20 that scaling studies suggest
  as compute-optimal, and the test loss was still falling; more data would help more than more epochs.
- 1,024-token context, English only, learned absolute positions.
- Base-model generation uses a KV cache, but the SFT evaluation decoder does not, so evaluating the
  Editor on CPU is slow.
- Facts are unreliable. Use the base model for structure and style, not knowledge.
- Standalone evaluation numbers come from CPU-sized subsets (standard error about 2 points on
  HellaSwag).
- The instruction-tuned Editor does **not work yet** (worse than copying the input on a 200-example
  test, even with the safety check), and synthetic corruption may not match real messy text.
- The base model is a v1. A Llama-style v2 (RMSNorm, RoPE, GQA, SwiGLU) is planned on the same data
  for a fair comparison ([ADR-0015](docs/adr/0015-deferred-and-rejected-ideas.md)).
- The hosted playground works only while the maintainer's PC is live (the header shows online/offline); the
  site itself is static ([ADR-0018](docs/adr/0018-split-deployment.md),
  [ADR-0019](docs/adr/0019-local-model-behind-a-tunnel.md)).

## Data and license

Data source: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
(`sample-10BT`), released under ODC-By 1.0. The code in this repository is released under the [MIT License](LICENSE).
