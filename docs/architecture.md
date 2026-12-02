# SarthLLM: architecture and pipeline

SarthLLM is a 124-million-parameter GPT-2-style language model, built from scratch in PyTorch following Sebastian Raschka's *Build a Large Language Model (From Scratch)*. It was pretrained on 495M tokens of FineWeb-Edu on a free Kaggle T4 GPU. This document explains how the whole project fits together. Two companions go deeper:

- `metadata.md`: the exact settings, logs and results of the training run.
- `adr/`: architecture decision records, why each choice was made (legacy ids map in `designdecisions.md`).

Also see [`project-structure.md`](project-structure.md) for the annotated tree and
[`../GLOSSARY.md`](../GLOSSARY.md) for the vocabulary.

## 1. Status

| Stage | State |
|---|---|
| Data: download, tokenize, shard | Done |
| Model: GPT-2 small architecture | Done (124,439,808 parameters) |
| Pretraining, run-001 | Done: 1,888 steps, test loss 3.852 |
| Evaluation (held-out loss, perplexity, HellaSwag) | Done: 3.891 / 48.9 / 31.2% acc_norm on CPU-sized subsets |
| Instruction fine-tuning (text-cleanup Editor) | Trained on Kaggle (12,500 steps, best val loss 0.919 at step 750). Quality is poor: on a 20-example check it is worse than copying the input. See `instruction_tuning.md` |
| Web app (Vite + React) + local playground | `apps/web` and `scripts/serve_frontend.py`, see [ADR-0014](adr/0014-web-stack-and-generated-data.md) |
| Automated tests | Done: 29 pytest tests |
| Terminal CLI, KV cache, Docker, Hugging Face release | Planned |
| Llama-style v2 for comparison | Planned, after v1 is released |

## 2. System diagram

```mermaid
flowchart LR
  subgraph DATA["Data (local machine)"]
    FW["FineWeb-Edu sample-10BT<br/>parquet files"] --> DL["download_raw"]
    DL --> BS["build_shards<br/>tiktoken gpt2, uint16"]
    BS --> SH[("Shards + meta.json")]
  end

  SH -->|push| HFD[("HF dataset repo<br/>private")]
  HFD -->|pull| TR

  subgraph KAGGLE["Kaggle T4 sessions"]
    TR["pretrain loop<br/>fp16, AdamW, grad accumulation"] --> CK[("Checkpoints, best.pt,<br/>metrics.jsonl")]
    SFT["SFT: build_data + train<br/>response-only loss"]
  end

  CK <-->|"hub_sync, about every 60 min"| HFR[("HF runs repo<br/>private")]
  CK --> EV["evaluate.py and sample.py"]
  EV --> EVJ[("artifacts/eval/*.json")]
  CK -->|"warm start"| SFT
  SFT --> ED[("Editor weights<br/>trained, quality poor")]

  EVJ --> SD["build_site_data.py"]
  CK --> SD
  SD --> PJ[("apps/web/src/data/project.json")]
  PJ --> WEB["apps/web<br/>Vite + React site"]
  CK --> SRV["serve_frontend.py<br/>POST /api/generate"]
  ED -.-> SRV
  SRV -.->|"playground"| WEB
```

Solid arrows exist today. Dotted arrows are optional or pending. The Python and web halves share data
only through `project.json` ([ADR-0001](adr/0001-monorepo-python-plus-web.md)).

## 3. The pipeline end to end

```
 HuggingFaceFW/fineweb-edu (sample-10BT, parquet)
        |  download_raw.py            first N parquet files, resumable
        v
 artifacts/raw/fineweb_edu/*.parquet
        |  build_shards.py            tokenize (tiktoken gpt2), add <|endoftext|>, write uint16
        v
 artifacts/data/fineweb_edu/shard_000.bin ... + meta.json
        |  push to private HF dataset repo  (Sarthakhq/sarthllm-fineweb-edu-1b)
        v
 [Kaggle T4 session]  pull shards  ->  TokenShards  ->  Sarthllm_Dataset  ->  train/test split  ->  DataLoader
        |                                                                             |
        |                                                                             v
        |                                                              SarthLLM (12 transformer blocks)
        |                                                                             |
        |                       loss, AdamW, LR schedule, fp16, grad accumulation <---+
        v
 checkpoints (ckpt_*.pt, best.pt) + metrics.jsonl
        |  hub_sync.py                every ~60 min and at session end
        v
 private HF model repo  (Sarthakhq/sarthllm-runs)  <--- next session pulls the newest checkpoint and resumes
        |
        v
 sample.py (read the text it writes)   evaluate.py (test loss, HellaSwag)   release
```

## 4. Repository map

The annotated tree of the whole monorepo is in [`project-structure.md`](project-structure.md). In
short: `configs/` holds every setting, `src/sarthllm/{data,model,train,eval,sft}` is the package,
`scripts/` holds standalone commands, `tests/` the pytest suite, `apps/web` the website, and `docs/`
everything you are reading.

## 5. How each part works

### 5.1 Data
1. **Download:** `download_raw.py` lists the parquet files of FineWeb-Edu `sample-10BT`, sorted by name, and downloads the first N (`raw_files`). Sorted order means "the first N files" is the same every time.
2. **Tokenize and shard:** `build_shards.py` reads documents in order, drops those shorter than 200 characters, tokenizes in batches of 1,000 documents, and appends `<|endoftext|>` (id 50256) to each one. Token ids are stored as `uint16`. Whole documents are written into shards of about 100M tokens. After every shard it rewrites `meta.json` (document counter, shard list, token totals). A rerun resumes from the counter.
3. **Read:** `TokenShards` presents all shards as one long array of tokens without loading them into RAM (memory-mapped files). It also stops at `max_tokens`, the training budget.
4. **Windows:** `Sarthllm_Dataset` cuts that stream into non-overlapping windows of 1,024 tokens. For each window the input is tokens `[i, i+1024)` and the target is the same tokens shifted by one, `[i+1, i+1025)`, so every position is trained to predict the next token.
5. **Split:** windows are split randomly (seeded) into 99% train and 1% test. With 500M tokens there are 488,281 windows: 483,399 train and 4,882 test.

### 5.2 Model
For input ids of shape `[batch, tokens]`:
1. Look up token embeddings and learned position embeddings (each 768-dim) and add them.
2. Pass through 12 identical transformer blocks. Each block does two steps:
   - `x = x + Dropout(Attention(LayerNorm(x)))`
   - `x = x + Dropout(FeedForward(LayerNorm(x)))`
3. Apply a final LayerNorm.
4. Project to 50,257 scores per position (the logits) with the output head, which shares its weights with the token embedding.

Inside attention: the input is projected into queries, keys and values, split into 12 heads of 64 dimensions, each head computes causal softmax(QKᵀ/√64)·V (a token only sees itself and earlier tokens), the heads are merged and mixed by an output projection.

### 5.3 One training step
1. Set the learning rate for this step from the warmup + cosine schedule.
2. Repeat 64 times: take a micro-batch of 4 windows, run the model under fp16 autocast, compute cross-entropy, divide it by 64, and backpropagate (the gradients add up). That is 256 windows or 262,144 tokens per optimizer step.
3. Unscale the gradients, clip their norm to 1.0, step AdamW, update the gradient scaler.
4. Log loss, learning rate, gradient norm and tokens per second. Every 250 steps, measure test loss on 20 batches and print a text sample. Every 15 minutes save a checkpoint. Every 60 minutes upload to the Hub.

### 5.4 Training across several sessions
A Kaggle session lasts about 9 hours and its disk disappears afterwards, so a run of about 14.5 hours needs resuming:
1. A thin notebook clones the repo, installs it and downloads the shards.
2. `pretrain.py` calls `pull_latest`, which checks the token, creates the runs repo if needed and downloads the newest checkpoint.
3. It restores the model, optimizer, gradient scaler and step counter, refuses to continue if a setting that defines the schedule or data order changed, and skips the windows already consumed (the shuffled order is fixed by the seed).
4. At `max_runtime_minutes` (500) it saves, uploads and exits cleanly. The same path runs on Ctrl+C or SIGTERM.

### 5.5 Evaluation and sampling
- `sample.py` loads `best.pt` and generates from a list of prompts, greedy and sampled; `--output` saves a JSON file used by the dashboard.
- `evaluate.py` recomputes the exact test split used in training (same seed, ratio and token budget read from `train.yaml`), reports loss and perplexity, and scores HellaSwag by picking the ending the model finds most likely. It accepts `--weights` for local checkpoints and downloads the official `Rowan/hellaswag` validation parquet.
- `scripts/serve_frontend.py` serves a small `/api/generate` endpoint backed by the real checkpoint for the playground.

## 6. Where things live

| Thing | Location |
|---|---|
| Code | GitHub, [`Sarthak-builds/sarthLLM`](https://github.com/Sarthak-builds/sarthLLM) (tag `run-001` pending, commit `8401964`) |
| Tokenized dataset | private HF dataset repo `Sarthakhq/sarthllm-fineweb-edu-1b` |
| Checkpoints, `best.pt`, `metrics.jsonl` | private HF model repo `Sarthakhq/sarthllm-runs` |
| Training compute | Kaggle notebook, one T4 GPU |
| Local machine | development, shard building, evaluation on small samples |

## 7. Reproduce

```bash
uv sync
uv run python -m sarthllm.data.download_raw --config configs/data.yaml
uv run python -m sarthllm.data.build_shards --config configs/data.yaml
# training, on a GPU machine with HF_TOKEN set and shards in artifacts/data/fineweb_edu
python -m sarthllm.train.pretrain
# afterwards
uv run python scripts/sample.py
uv run python scripts/evaluate.py --weights artifacts/runs/pretrain/best.pt
# website
uv run python scripts/build_site_data.py
npm install && npm run web:dev          # interactive site
uv run python scripts/serve_frontend.py # local server for the live playground endpoint
# tests
uv run pytest -q
```

## 8. Known limits
- The model has 124M parameters and saw about 4 tokens per parameter, far fewer than the roughly 20 that scaling studies suggest as compute-optimal. It writes fluent text but its facts are unreliable.
- The context is 1,024 tokens, English only.
- No KV cache yet, so generation recomputes the whole sequence for every new token. 