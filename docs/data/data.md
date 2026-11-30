## 0. Where the data comes from

| Item | Value |
| --- | --- |
| Dataset | `HuggingFaceFW/fineweb-edu`, config `sample-10BT` (~10B GPT-2 tokens total) |
| What we take | First ~1B tokens by streaming (no full download) |
| Why | Already quality-filtered (educational classifier) and deduplicated; best quality per token at small scale |
| License | ODC-By 1.0 (confirm on the dataset card, note in `docs/data.md`) |
| Access | Public. Set `HF_TOKEN` anyway for better rate limits |
| Output size | ~1B tokens x 2 bytes = ~2 GB of shards from 4.01 GB of parquet |
| Build time | Roughly 30–90 min, mostly network-bound (rough guess) |
| Where to build | Kaggle CPU session (fast network, **no GPU quota used**). Smoke test locally |
| HF dataset repo | `Sarthakhq/sarthllm-fineweb-edu-1b` (private) — push/pull instead of rebuilding |

## 1. What `configs/data.yaml` controls

```yaml
# source
dataset: HuggingFaceFW/fineweb-edu
raw_prefix: sample/10BT/
raw_files: 2                      # number of parquet files to download
raw_dir: artifacts/raw/fineweb_edu

# build
text_field: text
out_dir: artifacts/data/fineweb_edu
shard_tokens: 100000000           # 100M tokens per shard (~200 MB)
target_tokens: 1000000000         # stop after 1B tokens
min_chars: 200                    # drop tiny docs
batch_docs: 1000                  # docs tokenized per batch
num_threads: 4                    # tiktoken encoder threads
```

### Source keys (used by `download_raw.py`)

- `dataset`, `raw_prefix`: which repo and which folder inside it. `raw_prefix` is `sample/10BT/`, not `sample-10BT/train` — the parquet files live at `sample/10BT/000_00000.parquet` etc.
- `raw_files`: how many `.parquet` files to pull. Sorted by path, so this takes the *first* N.
- `raw_dir`: destination. Inside `artifacts/`, so it is gitignored.

### Build keys (used by `build_shards.py`)

- `text_field`: parquet column holding the document text.
- `out_dir`: where `shard_*.bin` and `meta.json` are written.
- `shard_tokens`: flush a shard once this many tokens are buffered.
- `target_tokens`: stop the build here.
- `min_chars`: drop documents shorter than this (they teach nothing and waste shards).
- `batch_docs`: documents per `encode_batch` call.
- `num_threads`: threads passed to `tiktoken.encode_batch`.

## 2. How `download_raw.py` uses it

`src/sarthllm/data/pipeline/download_raw.py` reads `configs/data.yaml` and:

1. Lists `.parquet` files under `raw_prefix` via `HfApi().list_repo_tree` (recursive).
2. Picks the first `raw_files` (sorted by path).
3. Downloads them to `raw_dir` with `huggingface_hub.hf_hub_download`.
4. Skips full repo download — only the files we need.

> Note: raw `.parquet` stays in `artifacts/raw/fineweb_edu/` (gitignored). `build_shards.py` then produces the `.bin` shards in `artifacts/data/fineweb_edu/`. See `tokens-and-dataset.md`.

Measured: `raw_files: 2` → 4.01 GB of parquet → 1,003,832,771 tokens.

## 3. Connection summary

- Config is the single source of truth (`configs/data.yaml`).
- `pipeline/download_raw.py` fetches raw parquet.
- `pipeline/build_shards.py` turns parquet into `uint16` shards + `meta.json`.
- `shards.py` / `dataset.py` read those shards during training — see `tokens-and-dataset.md`.