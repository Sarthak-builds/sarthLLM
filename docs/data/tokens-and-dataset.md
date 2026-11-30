# Data pipeline: parquet to token windows

Full walkthrough of what we built and why. For where the raw text comes from, see `data.md`.

## 0. Layout

```
src/sarthllm/data/
├── tokenizer.py            encode/decode (used by both stages)
├── shards.py               TokenShards       ← reads .bin files   (training side)
├── dataset.py              Sarthllm_Dataset  ← makes windows     (training side)
└── pipeline/                                  ← one-off build scripts
    ├── download_raw.py     HF dataset -> raw parquet
    ├── build_shards.py     raw parquet -> .bin shards
    └── hub_io.py           push/pull shards to a HF dataset repo
```

The split is **build-time vs training-time**. `pipeline/` writes into `artifacts/`, is run by hand once, and needs the heavy deps (`pyarrow`, `tqdm`). The other three are imported every training step. All imports are absolute (`sarthllm.data.*`).

## 1. Stage 1 — `download_raw.py`

Lists the repo tree under `raw_prefix`, sorts, takes the first `raw_files`, downloads each into `raw_dir`.

- **Why not `snapshot_download` the whole dataset?** `fineweb-edu` is ~1.4 TB. We need 4 GB.
- **Why keep the parquet locally instead of streaming during tokenization?** The build is resumable via `docs_consumed`, so a re-run is local disk speed rather than network speed.

Observed: 2 parquet files = **4.01 GB**.

## 2. Stage 2 — `tokenizer.py`

GPT-2 BPE via tiktoken. Vocab is **50,257 ids (0–50256)**.

- `EOT_ID = 50256` is appended after every document so the model learns document boundaries.
- `encode_docs` uses `encode_batch(..., num_threads=4)`. tiktoken's encoder is Rust and releases the GIL, so this is a real multi-core speedup, not fake parallelism.
- `disallowed_special=()` stops the tokenizer from throwing on documents that happen to contain `<|endoftext|>` literally.

## 3. What is a shard?

> A shard is **only** a `.bin` file of token ids. Not text. Not a train/test split. Nothing else.

`shard_000.bin` is the first chunk of the token stream; `shard_001.bin` continues exactly where it stopped.

**Why shard instead of one big file?**

| | One 2 GB file | 10 × 200 MB shards |
| --- | --- | --- |
| Crash resume | re-tokenize everything | redo at most one shard |
| Partial reads | works | works |
| Upload to Kaggle/HF | one 2 GB object | ten retryable 200 MB objects |
| Upload resume | restarts the whole file | skips shards already uploaded |

`configs/data.yaml` sets `shard_tokens: 100000000` → ~200 MB per shard.

## 4. Why `uint16`

| dtype | max | bytes/token | 1B tokens |
| --- | --- | --- | --- |
| `uint8` | 255 | 1 | **too small** — vocab is 50,257 |
| **`uint16`** | **65,535** | **2** | **~2 GB** |
| `uint32` | 4.3e9 | 4 | ~4 GB |
| `int64` | — | 8 | ~8 GB |

- GPT-2's 50,257 ids fit in `uint16`. `uint8` would not.
- Halving vs `uint32` = less disk, less page-cache pressure, faster uploads, less read per batch.
- **Conversion happens at batch time only.** `TokenShards.read` ends with `.astype(np.int64)` because `nn.Embedding` and the cross-entropy loss require int64. Only the ~1024-token window read is converted, never the whole file.
- Hard limit: vocab ≤ 65,536. Llama-3 (~128k) would need `uint32`. That is why `dtype` is recorded in `meta.json`.

Observed: 4.01 GB text → **2.01 GB** of shards, ~2× smaller than the source.

## 5. Stage 3 — `build_shards.py`

Reads parquet in sorted file order → drops docs shorter than `min_chars` → encodes in batches of `batch_docs` → buffers ~`shard_tokens` → writes a `uint16` shard → rewrites `meta.json` → repeats until `target_tokens`.

- `N` tokens written as `uint16` → `N * 2` bytes.
- The `for ... else` block flushes whatever is left when raw data runs out before the target, and warns.

## 6. Why `meta.json`

A `.bin` file is raw bytes with no header. Nothing inside says its dtype, which tokenizer produced it, or where it came from. `meta.json` is the manifest:

```json
{"tokenizer": "gpt2", "dtype": "uint16", "eot_id": 50256,
 "docs_consumed": 972003,
 "shards": [{"file": "shard_000.bin", "tokens": 100208401}],
 "total_tokens": 1003832771}
```

- `docs_consumed` → a rerun resumes there and skips already-tokenized docs.
- `shards[].tokens` → the reader asserts `file size == tokens * 2`, which catches truncated downloads.
- `dtype` / `tokenizer` / `eot_id` → self-describing; a future reader never has to guess.
- Written **atomically** (`save_meta` writes `.tmp`, then `os.replace`), so a crash never leaves a half-written manifest.

## 7. Publishing — `pipeline/hub_io.py` or the `hf` CLI

Pushed to `Sarthakhq/sarthllm-fineweb-edu-1b` (private, byte-size verified against local).

```bash
uv run hf upload Sarthakhq/sarthllm-fineweb-edu-1b artifacts/data/fineweb_edu --repo-type=dataset
uv run hf download Sarthakhq/sarthllm-fineweb-edu-1b --repo-type=dataset --local-dir artifacts/data/fineweb_edu
```

- **Why publish?** Rebuilding locally costs 30–90 min and 4 GB of download. Pulling 2 GB of finished shards on Kaggle is faster and uses no GPU quota.
- `huggingface_hub` already ships the `hf` CLI — `uv run hf` works, no global installer or execution-policy bypass needed.
- **Visibility differs between the two paths:** `hub_io.push` defaults to `private=True`; `hf upload` against a **new** repo creates it **public**. Passing `--public` later does not flip an existing repo's visibility.

## 8. Stage 4 — `TokenShards` (`shards.py`): the reader

The abstraction that makes shard files invisible to the rest of the code.

- Loads `meta.json`, asserts `dtype == "uint16"`, asserts each shard's size matches, and presents all shards **in order as one long stream**.
- `__len__` → number of tokens in the stream.
- `read(start, end)` → ids `[start, end)` as int64. **Walks across shard boundaries** if the slice straddles files, then concatenates — that is why a window spanning two files still returns one array.
- **Memmaps lazily**: `np.memmap(..., mode="r")` on first touch. Constructing the dataset does not read 2 GB; the OS page cache serves reads. This is why all windows are not resident in RAM.
- `max_tokens` stops early → a 500M-token experiment touches only 5 of the 10 shards.
- Callers never see a path, only `len(tokens)` and `tokens.read(...)`.

## 9. Stage 5 — `Sarthllm_Dataset` (`dataset.py`): input/target

```python
i = idx * self.stride
token_ids = self.tokens.read(i, i + self.max_length + 1)   # T + 1 tokens
input_chunk  = torch.from_numpy(token_ids[:-1])           # T tokens
target_chunk = torch.from_numpy(token_ids[1:])            # T tokens
```

**Why read `T + 1` and shift?** Language modeling is next-token prediction. To predict tokens `1..T` you need tokens `0..T` as input, so the target is literally the input stream shifted right by one. No labels are stored, nothing is duplicated in memory.

`__len__ = (len(tokens) - max_length - 1) // stride + 1` — the number of starts that fit. The `-1` is the same extra token for the target.

## 10. `stride`

- `stride == max_length` (default) → windows **do not overlap**; each token is trained on exactly once.
- `stride < max_length` → overlapping windows. More of them, but tokens repeat.
- `stride > max_length` → **silent gaps**; tokens between windows are never trained on.

Measured on a 1000-token stream with `max_length=4`: `stride=1` → 996 windows, `stride=4` → 249. Both start at the same place (`[464, 13362, 12091, 198]`), just at different offsets.

## 11. The split

```python
tokens   = TokenShards("artifacts/data/fineweb_edu", max_tokens=500_000_000)
dataset  = Sarthllm_Dataset(tokens, max_length=1024)
train_ds, test_ds = train_test_split(dataset, test_ratio=0.01)

train_loader = create_dataloader(train_ds, shuffle=True)
test_loader  = create_dataloader(test_ds, shuffle=False, drop_last=False)
```

- `random_split` shuffles **window indexes** with `seed=2104`, 99/1, returning two `Subset`s. Deterministic across runs.
- `create_dataloader` knows nothing about train vs test — shuffling is the caller's choice. Use `shuffle=False` for test or the loss moves around between eval checks, and `drop_last=False` so no window is discarded.

**This is not the book's split.** Chapter 5 slices the *text* first (`text[:split_idx]` / `text[split_idx:]`), so the held-out part is a contiguous tail. Here, with `stride == max_length` windows don't overlap, but a test window can still sit between two train windows **from the same document**. Fine for a pipeline check. For a real held-out loss, cut the stream by token index *before* building the dataset, the way `TokenSplit` did.

## 12. The three token budgets

| Name | Where | Meaning |
| --- | --- | --- |
| `shard_tokens` | build config (`configs/data.yaml`) | Size of each shard file (100M tokens, ~200 MB) |
| `target_tokens` | build config (`configs/data.yaml`) | How many tokens to build in total (1B) |
| `max_tokens` | `TokenShards(...)` | How many built tokens to use for *this* run (500M) |

Three different numbers on purpose: build once at 1B, then run shorter experiments against a prefix without rebuilding.

## 13. Measured end-to-end numbers

| Step | Value |
| --- | --- |
| Raw parquet | 4.01 GB (2 files) |
| Tokens built | 1,003,832,771 |
| Docs consumed | 972,003 |
| Shards | 10 × ~200 MB = 2.01 GB |
| `max_tokens=500M` | 500,000,000 tokens, 5 shards used |
| Windows @ `max_length=1024` | 488,281 |
| Train / test windows | 483,399 / 4,882 |
| Train batches @ `batch_size=8` | 60,424 (`drop_last=True`) |
| Batch shape / dtype | `(8, 1024)` / `torch.int64` |
| `x[:, 1:] == y[:, :-1]` | `True` (target is the input shifted by one) |

Window count cross-check: `(500_000_000 - 1024 - 1) // 1024 + 1 = 488_281`.

Decoded sample from the loader confirms real text: *"the company did not become aware of a problem until its sales fell slightly in 1966..."*

## 14. Caveats and known gaps

- **Not the book's split** — see §11.
- `stride > max_length` silently skips tokens; `stride < max_length` double-counts them.
- `Sarthllm_Dataset.__len__` returns `<= 0` when `len(tokens) <= max_length` (e.g. a very small `max_tokens` smoke run). Needs a guard or a clearer error.
- `num_workers=0` keeps startup simple; memmap makes workers cheap later. Raise once the pipeline is verified.
- A `sarthllm clean` CLI is still planned; the scripts and dashboard are the current entry points.
- Automated tests now cover the important safety properties with tiny synthetic shards: cross-shard `read`, the `x[:, 1:] == y[:, :-1]` shift, stride 1 vs 4, and a disjoint split. See `tests/test_data.py`.
- `scripts/check_loader.py` was fixed to import `Sarthllm_Dataset`; it still works as a manual check against the real shards.
- `pipeline/hub_io.py` overlaps with the `hf` CLI. Keep for programmatic use, or drop it.
