# SarthLLM

A 124-million-parameter GPT-2-style language model built from scratch in PyTorch, trained on
FineWeb-Edu with a single free Kaggle T4, plus standard evaluation, an instruction-tuning path
for text cleanup, and a dashboard frontend.

SarthLLM is deliberately small and inspectable: every stage — tokenization, sharding, the dataset,
attention, the training loop, checkpoint/resume, evaluation, and the SFT pipeline — lives in this
repository.

![status](https://img.shields.io/badge/base%20model-run--001%20complete-5eead4)
![parameters](https://img.shields.io/badge/parameters-124%2C439%2C808-818cf8)
![tests](https://img.shields.io/badge/tests-29%20passing-34d399)

## Results at a glance

| Metric | Value |
|---|---|
| Parameters | 124,439,808 (12 layers, 12 heads, 768 dims, 1,024 context) |
| Training tokens | 494,927,872 (1,888 optimizer steps, one pass) |
| Final train loss | 3.901 |
| Final test loss | **3.852** (in-run eval, 20 batches) |
| Perplexity | **47.1** (`exp(3.852)`) |
| Held-out loss (standalone eval) | 3.891 on 200 test windows |
| HellaSwag `acc` / `acc_norm` | **31.0% / 31.2%** ± 2.1 on 500 examples (random = 25%) |
| Throughput | ~9,451 tokens/s on a T4 |
| Training time / compute | ~14.5 hours over 2 sessions, one Tesla T4 (16 GB) |

The model learned English structure and style, not reliable facts. Greedy decoding loops; sampled
output is grammatical and topical but can be confidently wrong. That is expected for a 124M model
trained on ~0.5B tokens (about 4 tokens per parameter).

## What is in the repo

| Area | Status | What it does |
|---|---|---|
| Data pipeline | Done | Downloads FineWeb-Edu parquet, tokenizes with GPT-2 BPE, writes resumable `uint16` shards + `meta.json` |
| Model | Done | GPT-2 small architecture: pre-norm blocks, fused causal SDPA, GELU FFN, tied embeddings |
| Pretraining | Done | fp16 autocast, gradient accumulation, AdamW, warmup + cosine, clipping, evaluation, sampling |
| Reliability | Done | Atomic newest-two checkpoints, best model, corrupt-file fallback, HF Hub sync, time limits |
| Evaluation | Done | Held-out loss/perplexity and HellaSwag (official validation split), saved as JSON |
| SFT pipeline | Implemented + smoke-tested | Seeded corruption, prompt/loss mask, warm-start trainer, CER/EM/over-edit metrics, evaluator |
| Frontend | Done | Dependency-free dashboard with architecture, charts, results, samples, docs, and live playground |
| Tests | Done | 29 pytest tests covering model, data, checkpoints, tokenizer, SFT formatting/noise/metrics |
| Scaled SFT run | Next | The full 100k-example run needs GPU time |
| Release/CLI/Docker | Next | Public model card, `sarthllm clean` CLI, container image, `run-001` tag |

## Quickstart

```bash
uv sync --extra dev

# tests + lint
uv run pytest -q
uv run ruff check src scripts tests

# frontend (reads artifacts, exposes a live generation endpoint)
uv run python scripts/build_site_data.py
uv run python scripts/serve_frontend.py
# open http://127.0.0.1:8000
```

The dashboard works as static HTML too, but the playground needs the local server. The server loads
`artifacts/runs/pretrain/best.pt` if present and otherwise falls back to the Hub weights.

### Data

```bash
uv run python -m sarthllm.data.download_raw --config configs/data.yaml
uv run python -m sarthllm.data.build_shards --config configs/data.yaml
uv run python scripts/check_raw.py
uv run python scripts/check_loader.py
```

### Train (GPU machine with `HF_TOKEN`)

```bash
python -m sarthllm.train.pretrain --config configs/train.yaml
# short smoke run:
python -m sarthllm.train.pretrain --config configs/train.yaml --set max_steps=20 micro_batch_size=2
```

Training resumes automatically from the newest checkpoint in `out_dir` / the Hub runs repo and stops
cleanly at `max_runtime_minutes` so a new Kaggle session can continue.

### Evaluate and sample

```bash
uv run python scripts/evaluate.py --weights artifacts/runs/pretrain/best.pt \
  --test-windows 200 --hellaswag-limit 500
uv run python scripts/sample.py --weights artifacts/runs/pretrain/best.pt \
  --output artifacts/eval/samples.json
```

`evaluate.py` uses the standard definitions: held-out next-token cross-entropy, perplexity, and the
official HellaSwag validation split with `acc` and length-normalised `acc_norm` plus standard error.
The numbers in this README were measured on a CPU-sized subset; the full split is 4,882 windows and
10,042 HellaSwag examples. Rerun with `--test-windows 0 --hellaswag-limit 0` on a GPU for the full
benchmark. The subset is labelled in the results JSON and on the dashboard.

### Instruction tuning (SarthLLM Editor)

```bash
uv run python -m sarthllm.sft.build_data --config configs/sft.yaml
uv run python -m sarthllm.sft.train --config configs/sft.yaml
uv run python scripts/evaluate_sft.py --limit 50
```

The SFT task is multi-task text cleanup: punctuation, typos, spacing, combined noise, and identity
examples (to prevent over-editing). Loss is computed on response tokens only. The complete pipeline
has been smoke-tested end to end on a tiny dataset; a real instruction-tuned release needs the
documented GPU run. Smoke-test numbers are intentionally not presented as quality results.

## Project layout

```
configs/                  data, pretraining and SFT settings (single source of truth)
frontend/                 static dashboard + data/project.json (generated)
scripts/                  evaluate, sample, serve, build_site_data, checks
src/sarthllm/
  data/                   tokenizer, shards, dataset, download/build pipeline
  model/                  config, layers, attention, transformer, llm, generate, load
  train/                  loss, optimizer, checkpoints, Hub sync, pretrain loop
  eval/                   HellaSwag
  sft/                    noise, prompt format, data builder, dataset, trainer, metrics
 tests/                   pytest suite with tiny synthetic shards
docs/                     architecture, design, metadata/results, SFT plan, evaluation review
artifacts/                local data, runs, and eval outputs (gitignored)
```

## Evaluation review

Full write-up: [`docs/evaluation_review.md`](docs/evaluation_review.md).

- **Loss is healthy and honest.** Training and held-out loss differ by ~0.05 (noise), so there is no
  overfitting signal in a single pass over fresh tokens. Perplexity ~47 means the model is choosing
  among roughly 47 plausible next tokens rather than 50,257.
- **HellaSwag is above chance.** 31.2% `acc_norm` with ±2.1 standard error beats the 25% random
  baseline, which confirms the model learned common-sense continuation beyond simple fluency. It is
  still far below modern models, as expected at this scale.
- **Qualitative review matters.** The samples show the real limitation: fluent, well-formed, and
  factually unreliable. That is why the project pivots to a narrow cleanup task for SFT.
- **The evaluation code is reproducible.** The same seed rebuilds the exact split, and HellaSwag is
  fetched from the official `Rowan/hellaswag` validation parquet rather than a re-hosted copy.

## Frontend

The dashboard is deliberately dependency-free: plain HTML, CSS, JavaScript and hand-drawn SVG charts.
It renders:

- the project map and stage status;
- the architecture, parameter budget, and data pipeline;
- loss, learning-rate and throughput charts from `metrics.jsonl`;
- standard evaluation results with sample sizes and error bars;
- qualitative greedy/sampled generations;
- the implemented SFT pipeline and its smoke-test status;
- copy-ready reproduction commands;
- a live playground backed by `POST /api/generate`.

Rebuild its data after new runs or evaluations:

```bash
uv run python scripts/build_site_data.py
```

## Known limits

- ~4 tokens per parameter is below the ~20 compute-optimal point; more data would help more than
  more epochs.
- 1,024-token context, English only.
- No KV cache yet, so generation is slow on CPU.
- Facts are unreliable; use the base model for structure/style, not knowledge.
- The base model is a v1. A Llama-style v2 (RMSNorm, RoPE, GQA, SwiGLU) is planned on the same data
  for a fair comparison.

## Data and license

Source: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`),
license ODC-By 1.0. Tokenized shards and checkpoints are stored in private Hugging Face repos; see
`configs/*.yaml` and `docs/` for the exact settings.
