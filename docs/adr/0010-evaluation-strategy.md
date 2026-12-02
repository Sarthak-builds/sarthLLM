# ADR-0010: Evaluate with held-out loss, HellaSwag and read samples

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** E1-E3, T12

## Context

A loss curve alone does not say whether a model is useful, and a single benchmark on a 124M model is
noisy. The only available hardware for the standalone evaluation after training was a CPU laptop.

## Decision

- **Held-out loss and perplexity** on the exact test windows excluded from training
  ([ADR-0006](0006-windows-and-fixed-seed-split.md)), rebuilt from the config and seed.
- **HellaSwag** from the official `Rowan/hellaswag` validation parquet, scoring the ending with the
  best total (`acc`) and per-token average (`acc_norm`, also written `acc_norm_token`) log-probability,
  with a standard error. The evaluator also reports `acc_norm_bytes` (total log-probability divided by
  the ending's UTF-8 length), the lm-eval-style number comparable with published scores; the
  recorded run-001 results predate it, so only the per-token figure exists for the base model.
  Random guessing is 25%.
- **Qualitative samples**: greedy and sampled generations (temperature 0.8, top-k 50), read by a
  human and shown on the site.
- Subsets are allowed (`--test-windows`, `--hellaswag-limit`) and are **labelled in the results
  JSON** and on the site. The numbers in the README use 200 test windows and 500 HellaSwag examples.

## Consequences

- Results are reproducible: `acc_norm` 0.312 with standard error 0.0207 on 500 examples, held-out
  loss 3.891 (perplexity 48.9) on 200 windows, measured on CPU.
- The full split is 4,882 windows and 10,042 HellaSwag examples (standard error about 0.45%). Subset
  differences below about 2 points are noise.
- The in-run test loss (3.852, 20 batches) and the standalone loss (3.891, 200 windows) differ because
  they use different samples of the same split.
- HellaSwag is not meaningful for the SFT editor; it has its own metrics
  ([ADR-0011](0011-sft-text-cleanup-editor.md)).

## Alternatives considered

- **Loss only:** cheap, but hides repetition loops and says nothing about commonsense.
- **A broad harness such as lm-evaluation-harness:** heavy dependency; most tasks are at chance for
  a 124M model.
- **Re-hosted copies of HellaSwag:** the official source avoids silent differences.
