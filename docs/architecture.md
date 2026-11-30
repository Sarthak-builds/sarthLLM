# SarthLLM: architecture and pipeline

SarthLLM is a 124-million-parameter GPT-2-style language model, built from scratch in PyTorch following Sebastian Raschka's *Build a Large Language Model (From Scratch)*. It was pretrained on 495M tokens of FineWeb-Edu on a free Kaggle T4 GPU. This document explains how the whole project fits together. Two companions go deeper:

- `metadata.md`: the exact settings, logs and results of the training run.
- `designdecisions.md`: why each choice was made and what problem it solves.

## 1. Status

| Stage | State |
|---|---|
| Data: download, tokenize, shard | Done |
| Model: GPT-2 small architecture | Done (124,439,808 parameters) |
| Pretraining, run-001 | Done: 1,888 steps, test loss 3.852 |
| Evaluation (held-out loss, perplexity, HellaSwag) | Done: 3.891 / 48.9 / 31.2% acc_norm on CPU-sized subsets |
| Instruction fine-tuning (text-cleanup model) | Pipeline implemented and smoke-tested, see `instruction_tuning.md` |
| Web dashboard + local playground | Done: `frontend/` and `scripts/serve_frontend.py` |
| Automated tests | Done: 29 pytest tests |
| Terminal CLI, KV cache, Docker, Hugging Face release | Planned |
| Llama-style v2 for comparison | Planned, after v1 is released |

## 2. The pipeline end to end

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

## 3. Repository map

```
configs/
  data.yaml                 download and shard-building settings
  train.yaml                pretraining settings (single source of truth for training)
frontend/                   dependency-free dashboard (HTML/CSS/JS + generated JSON)
  index.html                the dashboard shell
  app.js                    rendering, charts, playground client
  data/project.js|json      generated from configs and artifacts
scripts/                    standalone commands, never imported by the package
  check_raw.py              counts tokens in the downloaded parquet files
  check_loader.py           sanity-checks shards, dataset and dataloader
  check_run.py              reads checkpoints and metrics from the HF runs repo
  sample.py                 generates text from best.pt, can write samples.json
  evaluate.py               held-out test loss and HellaSwag, writes results JSON
  evaluate_sft.py           SFT exact match, CER, over-edit, number preservation
  build_site_data.py        configs + artifacts -> frontend data
  serve_frontend.py         static frontend + /api/generate playground
src/sarthllm/
  data/
    download_raw.py         fetches parquet files from the Hub
    build_shards.py         parquet -> tokenized uint16 shards + meta.json (resumable)
    tokenizer.py            tiktoken gpt2 wrapper, end-of-text id, batch encoding
    shards.py               TokenShards: read-only view of all shards as one token stream
    dataset.py              Sarthllm_Dataset (sliding window), train/test split, DataLoader helper
    hub.py                  push/pull of the dataset to the Hub
  model/
    config.py               SARTHLLM_CONFIG (model shape, single source of truth)
    layers.py               LayerNorm, GELU, FeedForward, Residual
    multi_head_attention.py causal multi-head self-attention
    transformer.py          TransformerBlock (pre-norm, two residual sublayers)
    llm.py                  SarthLLM (embeddings, 12 blocks, final norm, tied output head)
    generate.py             greedy / temperature / top-k text generation
    load.py                 loads trained weights from the Hub
  train/
    loss.py                 next-token cross-entropy for a batch and for a loader
    optim.py                AdamW with selective weight decay, warmup + cosine LR
    checkpoint.py           atomic checkpoints, newest-two retention, best model, corrupt-file fallback
    hub_sync.py             pull / push of checkpoints with retries
    pretrain.py             the training loop
  eval/
    hellaswag.py            HellaSwag scoring (official HF validation parquet)
  sft/
    noise.py                seeded corruption functions
    format.py               Alpaca-style prompt, tokenization, response-only mask
    build_data.py           shards -> train/val/test JSONL
    dataset.py              SftDataset + dynamic-padding collate
    train.py                warm-start SFT loop
    metrics.py              EM, CER, over-edit, number preservation, baselines
tests/                      pytest suite with tiny synthetic shards
docs/                       this folder
```
Files may move as the project grows. Update this map when they do. Planned additions: `sft/` (instruction tuning), `cli/` (terminal app), `export/` (Hugging Face GPT-2 format).

## 4. How each part works

### 4.1 Data
1. **Download:** `download_raw.py` lists the parquet files of FineWeb-Edu `sample-10BT`, sorted by name, and downloads the first N (`raw_files`). Sorted order means "the first N files" is the same every time.
2. **Tokenize and shard:** `build_shards.py` reads documents in order, drops those shorter than 200 characters, tokenizes in batches of 1,000 documents, and appends `<|endoftext|>` (id 50256) to each one. Token ids are stored as `uint16`. Whole documents are written into shards of about 100M tokens. After every shard it rewrites `meta.json` (document counter, shard list, token totals). A rerun resumes from the counter.
3. **Read:** `TokenShards` presents all shards as one long array of tokens without loading them into RAM (memory-mapped files). It also stops at `max_tokens`, the training budget.
4. **Windows:** `Sarthllm_Dataset` cuts that stream into non-overlapping windows of 1,024 tokens. For each window the input is tokens `[i, i+1024)` and the target is the same tokens shifted by one, `[i+1, i+1025)`, so every position is trained to predict the next token.
5. **Split:** windows are split randomly (seeded) into 99% train and 1% test. With 500M tokens there are 488,281 windows: 483,399 train and 4,882 test.

### 4.2 Model
For input ids of shape `[batch, tokens]`:
1. Look up token embeddings and learned position embeddings (each 768-dim) and add them.
2. Pass through 12 identical transformer blocks. Each block does two steps:
   - `x = x + Dropout(Attention(LayerNorm(x)))`
   - `x = x + Dropout(FeedForward(LayerNorm(x)))`
3. Apply a final LayerNorm.
4. Project to 50,257 scores per position (the logits) with the output head, which shares its weights with the token embedding.

Inside attention: the input is projected into queries, keys and values, split into 12 heads of 64 dimensions, each head computes causal softmax(QKᵀ/√64)·V (a token only sees itself and earlier tokens), the heads are merged and mixed by an output projection.

### 4.3 One training step
1. Set the learning rate for this step from the warmup + cosine schedule.
2. Repeat 64 times: take a micro-batch of 4 windows, run the model under fp16 autocast, compute cross-entropy, divide it by 64, and backpropagate (the gradients add up). That is 256 windows or 262,144 tokens per optimizer step.
3. Unscale the gradients, clip their norm to 1.0, step AdamW, update the gradient scaler.
4. Log loss, learning rate, gradient norm and tokens per second. Every 250 steps, measure test loss on 20 batches and print a text sample. Every 15 minutes save a checkpoint. Every 60 minutes upload to the Hub.

### 4.4 Training across several sessions
A Kaggle session lasts about 9 hours and its disk disappears afterwards, so a run of about 14.5 hours needs resuming:
1. A thin notebook clones the repo, installs it and downloads the shards.
2. `pretrain.py` calls `pull_latest`, which checks the token, creates the runs repo if needed and downloads the newest checkpoint.
3. It restores the model, optimizer, gradient scaler and step counter, refuses to continue if a setting that defines the schedule or data order changed, and skips the windows already consumed (the shuffled order is fixed by the seed).
4. At `max_runtime_minutes` (500) it saves, uploads and exits cleanly. The same path runs on Ctrl+C or SIGTERM.

### 4.5 Evaluation and sampling
- `sample.py` loads `best.pt` and generates from a list of prompts, greedy and sampled; `--output` saves a JSON file used by the dashboard.
- `evaluate.py` recomputes the exact test split used in training (same seed, ratio and token budget read from `train.yaml`), reports loss and perplexity, and scores HellaSwag by picking the ending the model finds most likely. It accepts `--weights` for local checkpoints and downloads the official `Rowan/hellaswag` validation parquet.
- `scripts/serve_frontend.py` serves the dashboard and a small `/api/generate` endpoint backed by the real checkpoint.

## 5. Where things live

| Thing | Location |
|---|---|
| Code | GitHub, `Sarthak-builds/sarthLLM` (tag `run-001` pending, commit `8401964`) |
| Tokenized dataset | private HF dataset repo `Sarthakhq/sarthllm-fineweb-edu-1b` |
| Checkpoints, `best.pt`, `metrics.jsonl` | private HF model repo `Sarthakhq/sarthllm-runs` |
| Training compute | Kaggle notebook, one T4 GPU |
| Local machine | development, shard building, evaluation on small samples |

## 6. Reproduce

```bash
uv sync
uv run python -m sarthllm.data.download_raw --config configs/data.yaml
uv run python -m sarthllm.data.build_shards --config configs/data.yaml
# training, on a GPU machine with HF_TOKEN set and shards in artifacts/data/fineweb_edu
python -m sarthllm.train.pretrain
# afterwards
uv run python scripts/sample.py
uv run python scripts/evaluate.py --weights artifacts/runs/pretrain/best.pt
# dashboard
uv run python scripts/build_site_data.py
uv run python scripts/serve_frontend.py
# tests
uv run pytest -q
```

## 7. Known limits
- The model has 124M parameters and saw about 4 tokens per parameter, far fewer than the roughly 20 that scaling studies suggest as compute-optimal. It writes fluent text but its facts are unreliable.
- The context is 1,024 tokens, English only.
- No KV cache yet, so generation recomputes the whole sequence for every new token. 