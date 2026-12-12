# SarthLLM: metadata, configuration and results (run-001)

This is the record of what was used and what came out. `design_decisions.md` explains *why* each setting was chosen.

## 1. Run identity

| Item | Value |
|---|---|
| Run name | run-001 (pretraining of the base model) |
| Code | commit `8401964` ("minor corrections with claude"), used by session 2. The tag `run-001` is not created yet, and session 1's commit is not yet verified |
| Compute | Kaggle notebook, one NVIDIA T4 (16 GB), PyTorch 2.11.0+cu128, Python 3.13 on Kaggle |
| Local machine | Windows, `uv` environment, used for development and shard building |
| Sessions | 2 (steps 0 to 1,045, then 1,045 to 1,888) |
| Hugging Face repos | dataset `Sarthakhq/sarthllm-fineweb-edu-1b`, runs `Sarthakhq/sarthllm-runs` (both private) |

## 2. Data

| Item | Value |
|---|---|
| Source | `HuggingFaceFW/fineweb-edu`, subset `sample-10BT`, first 2 parquet files (license ODC-By 1.0, check the dataset card) |
| Filtering | documents under 200 characters dropped; the source is already quality-filtered and deduplicated |
| Tokenizer | tiktoken `gpt2`, vocabulary 50,257, `<|endoftext|>` = 50256 appended to every document |
| Storage | raw `uint16` shards of about 100M tokens (about 200 MB each) plus `meta.json` |
| Build target | 1B tokens (`target_tokens`) |
| Used for training | first 500M tokens (`max_tokens`), 5 shards |
| Windows | 488,281 non-overlapping windows of 1,024 tokens |
| Split | test 1% = 4,882 windows (about 5M tokens), train 483,399 windows |
| Passes over the data | 1 (each window seen once) |

`meta.json` fields: `tokenizer`, `dtype`, `eot_id`, `docs_consumed` (resume pointer), `shards` (file name and token count each), `total_tokens`.

## 3. Model

| Setting | Value |
|---|---|
| Layers / heads / embedding size | 12 / 12 / 768 (64 dimensions per head) |
| Context length | 1,024 tokens |
| Vocabulary | 50,257 |
| Dropout | 0.0 |
| Q/K/V bias | True (matches the original GPT-2) |
| Normalization | LayerNorm, applied before each sublayer (pre-norm) plus a final one |
| Activation | GELU (tanh approximation), feed-forward width 3,072 (4x) |
| Output layer | tied to the token embedding |

Parameter count: **124,439,808**.

| Part | Parameters |
|---|---|
| Token embedding (shared with the output head) | 38,597,376 |
| Position embedding | 786,432 |
| One transformer block | 7,087,872 (attention 2,362,368, feed-forward 4,722,432, two LayerNorms 3,072) |
| Twelve blocks | 85,054,464 |
| Final LayerNorm | 1,536 |

Without weight tying the model would have 163,037,184 parameters.

## 4. Training configuration (`configs/train.yaml`)

| Setting | Value | One-line reason |
|---|---|---|
| `max_tokens` | 500,000,000 | fits the free GPU quota (about 14.5 hours) |
| `test_ratio` | 0.01 | about 5M tokens is plenty for a precise loss estimate |
| `micro_batch_size` | 4 | 8.3 GB peak memory on the 16 GB T4 |
| `tokens_per_step` | 262,144 | 256 windows per update, a stable gradient |
| `peak_lr` / `min_lr` | 6.0e-4 / 6.0e-5 | the GPT-3 recipe for a 125M model, decaying to 10% |
| `warmup_steps` | 100 | about 5% of the run |
| `weight_decay` | 0.1 | standard regularization for GPT-style models |
| `beta1` / `beta2` | 0.9 / 0.95 | the GPT-3 setting, more responsive than the default 0.999 |
| `grad_clip` | 1.0 | guards against loss spikes |
| `eval_every` / `eval_batches` | 250 / 20 | a cheap, regular progress check |
| `checkpoint_every_minutes` | 15 | bounds lost work after a crash |
| `upload_every_minutes` | 60 | keeps a copy off the disposable Kaggle disk |
| `max_runtime_minutes` | 500 | stops cleanly before Kaggle's 9-hour limit |
| `seed` | 2104 | fixes the split, the shuffle and the initial weights |
| `hf_runs_repo` | `Sarthakhq/sarthllm-runs` | where checkpoints are stored between sessions |

Derived numbers: 256 windows per step, 64 micro-batches accumulated per step, 1,888 steps in total (483,399 // 256), 494,927,872 tokens seen.

Data settings (`configs/data.yaml`): `raw_files` 2, `shard_tokens` 100,000,000, `target_tokens` 1,000,000,000, `min_chars` 200, `batch_docs` 1,000, `num_threads` 4.

## 5. Results

### 5.1 Speed test (20 steps, micro-batch 4)
- Loss 10.954 at step 1 down to 8.909 at step 20, test loss 8.831 (even with the learning rate still in warmup).
- Throughput started at about 9,660 tokens/s and settled at about 8,500.
- Peak GPU memory 8.34 GB. Gradient norm fell from 8.04 to 1.79.
- The starting loss of 10.954 is close to ln(50,257) = 10.82, the loss of random guessing, which confirms the initialization.

### 5.2 Session 1: steps 0 to 1,045
- Stopped at the 500-minute limit (about 8.3 hours), saved and uploaded `ckpt_001045.pt`.
- At step 1,000: test loss 4.156.
- At step 1,040: train loss 4.188, 272,629,760 tokens seen, average of the last 50 logged speeds 9,221 tokens/s.

### 5.3 Session 2: steps 1,045 to 1,888
- Resumed from step 1,045 after downloading the 1.49 GB checkpoint at about 110 MB/s.
- Finished in about 6.5 hours, well inside the limit.

| Step | Train loss | Learning rate | Gradient norm | Tokens/s |
|---|---|---|---|---|
| 1,050 | 4.186 | 3.04e-4 | 0.45 | 9,466 |
| 1,100 | 4.147 | 2.80e-4 | 0.47 | 9,446 |
| 1,170 | 4.070 | 2.48e-4 | 0.40 | 9,446 |

### 5.4 Final
| Metric | Value |
|---|---|
| Steps / tokens seen | 1,888 / 494,927,872 |
| Final train loss | 3.901 |
| Final test loss | **3.852** (20 batches) |
| Perplexity | about 47 (exp 3.852) |
| Average speed | 9,451 tokens/s (about 27.7 s per step) |
| Training time | about 14.5 hours over 2 sessions |
| GPU quota used | about 15 of roughly 30 weekly hours |

The train loss is the last step only and the test loss comes from 20 batches (about 80 windows), so the 0.05 gap between them is noise.

### 5.5 Qualitative samples (best.pt, temperature 0.8, top-k 50)
- Greedy output loops: "The capital of France is the capital of France. The capital of France is..."
- Sampled output is grammatical and uses topic vocabulary but states false facts: "The capital of France is the seat of the United States Senate."
- A photosynthesis prompt produced words like "enzyme", "pH", "plant" and "chemical reaction" in sensible-looking but wrong sentences.
- Conclusion: the model learned English structure and style, not reliable facts. That fits a 124M model trained on about 0.5B tokens.

### 5.6 Standard evaluation (CPU-sized subsets)
Measured with `scripts/evaluate.py --weights artifacts/runs/pretrain/best.pt --test-windows 200 --hellaswag-limit 500`.

| Metric | Result |
|---|---|
| Held-out test loss, 200 windows | **3.891** |
| Perplexity | **48.9** |
| HellaSwag acc, 500 examples | **31.0%** |
| HellaSwag acc_norm, 500 examples | **31.2% ? 2.1%** (random = 25%) |

The full split is 4,882 test windows and 10,042 HellaSwag examples. The same code produces the full
benchmark with `--test-windows 0 --hellaswag-limit 0` on a GPU; the subset is reported here because
the evaluation was run on CPU. The in-run test loss of 3.852 and the standalone 3.891 agree within
the expected sampling noise, which is a good check that the reconstructed split matches training.

### 5.7 Run 2: continued pretraining (2026-12-11)
Warm start from run 1's `best.pt`, trained on the 500M tokens after the first run's budget, with the learning
rate re-warmed to 3e-4 (cosine to 3e-5). Same held-out windows as run 1. Config: `configs/train_continue.yaml`;
runbook: [continued-pretraining](runbooks/continued-pretraining.md); decision: [ADR-0020](adr/0020-continued-pretraining-and-editor-guard.md).

| Metric | Run 1 | Run 2 |
|---|---|---|
| Steps / tokens this run | 1,888 / 495M | 1,907 / 500M (995M in total) |
| Final test loss (in-run, 20 batches) | 3.852 | **3.592** |
| Test loss, 200 windows (CPU) | 3.891 | **3.628** |
| Perplexity, 200 windows | 48.9 | **37.6** |
| HellaSwag acc, 500 examples | 31.0% | 32.0% |
| HellaSwag acc_norm, 500 examples | 31.2% | 30.6% |
| Throughput | 9,451 tok/s | about 8,500 tok/s |
| Time | 14.5 h, 2 sessions | about 16 h, 2 sessions |

Test loss by step (run 2): 3.852 at 250, 3.789 at 500, 3.734 at 750, 3.685 at 1,000, 3.646 at 1,250,
3.617 at 1,500, 3.598 at 1,750, 3.592 at 1,907. The HellaSwag changes are inside the standard error (about 2
points), so there is no measured gain on that benchmark. The loss gain is real and was still shrinking slowly.

## 6. Logs and where to find them

- **`metrics.jsonl`** (one JSON record every 10 steps and at evaluation steps): `step`, `tokens_seen`, `lr`, `train_loss`, `grad_norm`, `tokens_per_sec`, `gpu_mem_gb`, and `test_loss` on evaluation steps. Stored in the run folder and in the Hub runs repo.
- **Hub runs repo files:** `ckpt_001888.pt` (final checkpoint with optimizer state, 1.49 GB), `best.pt` (best-test-loss model weights, 498 MB), `metrics.jsonl`.
- **Console log:** the Kaggle Logs tab of each notebook version.
- **Quick status command:** `uv run python scripts/check_run.py` prints the newest checkpoint, last step, losses and recent speed.
- **Checkpoint contents:** model, optimizer, gradient scaler, step, tokens seen, best test loss, model config, training config.

## 7. Problems found and how they were fixed

| Problem | Effect | Fix |
|---|---|---|
| `LayerNorm` stored `self.weights` but read `self.weight` | crash on the first forward pass | renamed to `weight` (also matches `nn.LayerNorm`) |
| `Residual.__init___` had three underscores | the constructor never ran | corrected to `__init__` |
| Embedding initialization missing in `llm.py` | with the tied head, initial logits are huge and the first loss is far above 10.8 | restored `std=0.02` for both embedding tables |
| Kaggle secret set as the wrong environment variable | 401 errors downloading the private dataset | variable `HF_TOKEN` |
| PyYAML reads `3e-4` as a string; mistyped override keys were ignored | wrong types or silently unused settings | typed overrides and an error on unknown keys |
| A Ctrl+C right after the optimizer step could save new weights under the old step number | one step trained twice on resume | the step is counted immediately after `scaler.update()` |
| A corrupt newest checkpoint crashed resume | loss of the whole resume | falls back to the older checkpoint |
| Tag `run-001` did not exist | the Kaggle cell silently used the latest `main` | create the tag, add `set -e` to the cell |
| Re-running the clone cell nested a second copy of the repo | wrong paths | idempotent clone cell |
| Strict dependency pins from `uv add` | `pip install` on Kaggle tried to replace its torch | loosened version floors |
| Kaggle disk is lost after every session | training could not continue across sessions | `hub_sync.py` plus `max_runtime_minutes` |

## 8. Open items
- Create the `run-001` tag on the verified commit.
- Run the full evaluation on a GPU (`--test-windows 0 --hellaswag-limit 0`).
- Add the loss curve (from `metrics.jsonl`) to the public model card.
- Release `sarthllm-base` on the Hugging Face Hub.
- Run the full 100k-example SFT recipe; the pipeline and smoke test are complete.
- Add the KV cache and the `sarthllm clean` CLI.