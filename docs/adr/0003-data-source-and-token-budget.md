# ADR-0003: FineWeb-Edu `sample-10BT`, a 500M-token budget, one epoch

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** D1, D2, D9, D14

## Context

A 124M model trained on a free GPU has a compute budget of roughly 14.5 GPU-hours. Within that budget
the quality of each token matters more than the quantity of raw web text. Streaming a dataset from the
Hub during a long build is fragile.

## Decision

- Source: **FineWeb-Edu `sample-10BT`** (educational-quality, deduplicated web text, license ODC-By
  1.0). We download the first 2 parquet files (4.01 GB), which gives **1,003,832,771 tokens**.
- Budget: train on the first **500M tokens** (`max_tokens`). 1,888 steps × 262,144 tokens =
  494,927,872 tokens actually consumed, in **one pass** (no repeated epochs).
- Download files once to disk instead of streaming, sorted by name so "the first N files" is stable.
- Drop documents shorter than 200 characters (`min_chars`).

## Consequences

- The model sees about 4 tokens per parameter, far below the ~20 suggested as compute-optimal. More
  data would help more than more epochs.
- Train and test loss stay almost equal (3.901 vs 3.852), so there is no overfitting signal.
- The data is English and educational: little code, dialogue or creative writing.
- Builds are repeatable and resumable, at the cost of about 4 GB of local disk.

## Alternatives considered

- **Raw web crawl (for example Common Crawl subsets):** noisier, worse per token at this scale.
- **Streaming from the Hub:** breaks on network drops and can vary between runs.
- **Several epochs over fewer tokens:** diminishing returns for pretraining; one pass over fresh data
  is simpler and cleaner.
- **About 2.5B tokens:** about 59 more GPU-hours for a modest gain, and it would break a fair v1/v2
  comparison.
