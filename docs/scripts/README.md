# Verification scripts

Small standalone scripts that check one stage of the pipeline by hand. None of them are
part of the package and none are automated - they exist so you can eyeball a stage before
building the next thing on top of it.

```
scripts/
├── check_raw.py      what is actually in the downloaded parquet
├── check_loader.py   do the shards read back as correct windows
└── embeddings.py     do token ids survive the embedding layer
```

Run any of them with `uv run python scripts/<name>.py` from the repo root.

## `check_raw.py` - stage 1

Inspects the downloaded parquet before tokenization, so you can tell "the download is broken"
apart from "the tokenization is broken".

- Walks `artifacts/raw/fineweb_edu` for `*.parquet`, sorted.
- Per file: row count (`ParquetFile.metadata.num_rows`) and the dataset's own `token_count` column.
- Prints the first document so you can eyeball that it is real text and not an error page.

Note it reads the `token_count` column, which FineWeb-Edu provides. That column is the
dataset's *estimate* under its own tokenizer - it will not exactly match our GPT-2 count,
so treat it as a sanity range, not ground truth.

## `check_loader.py` - stages 4 and 5

The most important script. Verifies `shards.py` and `dataset.py` against the real shards.

| Assertion | What it proves |
| --- | --- |
| `shards.read(b-5, b+5) == concat(a0[-5:], a1[:5])` | `read` crosses shard boundaries correctly - a window spanning two `.bin` files is stitched, not truncated |
| `train_ds.indices.isdisjoint(test_ds.indices)` | the 99/1 split does not leak windows between train and test |
| `(x[:, 1:] == y[:, :-1]).all()` | `target_chunk` is `input_chunk` shifted by one, i.e. the next-token labels line up |
| printed stride-1 vs stride-4 windows | overlapping vs non-overlapping windows behave differently, as documented |

Also prints window counts, batch shapes and dtypes, and a decoded text sample.

The importer was fixed to `Sarthllm_Dataset`; the script now runs against the real shards.

## `embeddings.py` - stage 6

Wires the data into the model for the first time: builds a batch, then a bare
`nn.Embedding`, to prove the ids survive tokenisation *and* embedding.

- `max_tokens=50_000_000` - smaller than the loader check, because this script does real work.
- `max_length` comes from `SARTHLLM_CONFIG["context_length"]` rather than being hardcoded,
  which is the right pattern: the dataset and the model must agree.
- `nn.Embedding(SARTHLLM_CONFIG["vocab_size"], ...)` - **first argument must be `vocab_size`,
  not `context_length`.** With `context_length` you get a `[1024, 768]` table and any token id
  ≥ 1024 raises `IndexError: index out of range in self`, which is nearly every real token
  (the `EOT` id alone is 50256).

Verified end to end:

| Check | Result |
| --- | --- |
| Batch shape / dtype | `(8, 1024)` `torch.int64` |
| Embedded shape / dtype | `(8, 1024, 768)` `torch.float32` |
| Max id in a real batch | 50256 (`<` vocab_size 50257) |

## Automated tests

The important assertions now live in `tests/`, using tiny synthetic shards so the suite runs in
seconds without the 2 GB dataset:

- `test_data.py`: cross-shard reads, shifted targets, strides, disjoint split, dtypes.
- `test_model.py`: parameter counts, causality, LayerNorm/GELU numerics, attention shapes.
- `test_sft.py`: prompt format, response-only loss mask, deterministic noise, metrics.
- `test_io.py`: tokenizer round trip, EOT, atomic checkpoint retention.

Run with `uv run pytest -q`.