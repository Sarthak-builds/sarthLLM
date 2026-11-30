# ADR-0004: GPT-2 BPE tokenizer and `uint16` shards with a manifest

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** D3-D6, D10

## Context

Tokenized data is the largest artifact in the project (about 2 GB) and moves between a laptop, the
Hugging Face Hub and Kaggle. Whatever format we choose is baked into every checkpoint and every SFT
dataset, so it is expensive to change later.

## Decision

- Tokenizer: `tiktoken` `gpt2` (50,257 tokens). Each document ends with `<|endoftext|>` (id 50256);
  a literal `<|endoftext|>` inside a document is encoded as plain text (`disallowed_special=()`).
- Storage: tokens as **`uint16`** (the vocabulary fits below 65,536) in `shard_NNN.bin` files of about
  100M tokens each, always cut at document boundaries, plus a `meta.json` manifest holding dtype,
  tokenizer, token counts and the resume pointer (`docs_consumed`). The result is 10 shards.
- Reading: `TokenShards` memory-maps the shards as one continuous stream and checks that
  `file size == tokens x 2 bytes`.

## Consequences

- Half the disk, RAM and transfer time of `int32`. A vocabulary above 65,536 would need `uint32`;
  `meta.json` records the dtype so that change is detectable.
- A crash loses at most one shard of work. A training budget is simply "use the first N shards".
- Non-English text and code whitespace tokenize inefficiently.
- Raw `.bin` files have no header, so they are meaningless without `meta.json`.

## Alternatives considered

- **Character or word-level tokenizer:** unknown-word problem, or very long sequences.
- **A custom BPE trained on FineWeb-Edu:** loses GPT-2 compatibility for no clear gain at this size.
- **One large file:** harder to upload, retry and resume.
- **`int32`/`int64` on disk:** double the storage for no benefit.
