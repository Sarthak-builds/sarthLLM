# ADR-0005: Atomic writes and a `docs_consumed` resume pointer in the data pipeline

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** D7, D8

## Context

Building shards takes a long time and runs on machines that can lose power, network or time. A
half-written `meta.json` or shard would silently corrupt every later training run.

## Decision

All files are written to a temporary path and moved into place with `os.replace`, which is atomic on
one filesystem. `meta.json` is rewritten only after a shard is completely written, and it stores
`docs_consumed`, the number of documents read so far (including those filtered out for being too
short). A rerun skips exactly that many documents.

## Consequences

- The manifest and the shards on disk always agree. At most one shard of work is repeated after a
  crash.
- Briefly needs room for two copies of a file.
- The same atomic-write habit is reused for checkpoints
  ([ADR-0009](0009-checkpoints-hub-sync-and-resume.md)).

## Alternatives considered

- **Write in place:** simplest, but a crash can leave a truncated file that looks valid.
- **Count only emitted documents:** after a resume, filtered documents would be re-read and the counts
  would drift from the manifest.
