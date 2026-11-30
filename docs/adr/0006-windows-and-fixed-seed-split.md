# ADR-0006: Non-overlapping 1,024-token windows and a fixed-seed 1% random split

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** D11-D13, D15, D16, T13

## Context

Evaluation is only trustworthy if test text never appears in training, and a resumed run must see the
same data in the same order as an uninterrupted run. Both properties are easy to break silently.

## Decision

- The token stream is cut into **non-overlapping windows** of 1,024 tokens (stride equals window), and
  windows may cross shard boundaries. Input is `[i, i+1024)`, target is the same window shifted by one.
- Windows are split 99% / 1% with `random_split` and **seed 2104**: 488,281 windows give 483,399 train
  and 4,882 test. The same seed also drives initial weights and shuffling.
- Training uses **one seeded permutation** of all train windows. Resuming at step N skips the first
  `N x 256` entries, so resume is exact even if `micro_batch_size` changes.
- DataLoader: shuffle, `drop_last`, `num_workers=0`.

## Consequences

- No leakage: windows do not overlap, so a train window never shares a token with a test window.
- Each token is a training target once per epoch, with fewer total windows than an overlapping scheme.
- `evaluate.py` and SFT data generation can rebuild the identical test split from config alone.
- The split is only leak-free *because* of non-overlap. Changing the stride invalidates it.
- A random window split puts neighbouring windows of one document on both sides. A document-level split
  would be stricter and is not done.

## Alternatives considered

- **Overlapping windows:** more examples, but repeated tokens waste compute and leak into the test set.
- **Per-shard processing:** drops the tail of every shard.
- **Worker processes in the DataLoader:** complexity (especially on Windows) for no gain with
  memory-mapped reads.
