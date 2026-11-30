# ADR-0008: Training recipe: AdamW, warmup + cosine, gradient accumulation, fp16

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** T1-T16

## Context

Training must be stable for 12 layers, fit a 16 GB T4 that has no bf16 support, and produce a
reasonable model in about 14.5 GPU-hours. Hyperparameters are cheap to write down and expensive to
change once a run has started, because several of them define the learning-rate schedule and data
order.

## Decision

| Choice | Value |
|---|---|
| Loss | next-token cross-entropy (random baseline ln 50,257 = 10.82) |
| Optimizer | fused AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only |
| Learning rate | peak 6e-4, 100 warmup steps, cosine decay to 6e-5 |
| Batch | 262,144 tokens per step = 256 windows = 64 micro-batches of 4, losses divided by 64 |
| Clipping | global gradient norm 1.0 |
| Precision | fp16 autocast with `GradScaler` (the T4 has no bf16) |
| Seed | 2104 for weights, split and shuffle |
| Logging | append-only `metrics.jsonl`; evaluation every 250 steps on 20 batches; `best.pt` on improvement |
| Safety | stop without saving on a non-finite loss; one GPU-to-CPU read per step |

These values come from the GPT-3 paper's 125M-parameter recipe, adapted to the batch size and token
budget of [ADR-0003](0003-data-source-and-token-budget.md).

## Consequences

- Loss fell smoothly from 10.95 to 3.901 with no spikes. The gradient norm was about 8 at the start
  and about 0.4-0.5 later, so clipping is now only a safeguard.
- Throughput is about 9,451 tokens/s; the whole run took about 14.5 hours across two sessions.
- The schedule is a pure function of the step number, so resume only needs the step counter.
- Micro-batch size only affects speed and memory, not results, so it may change between sessions.
- Peak learning rate, warmup, weight decay and the batch definition are locked once a run starts
  ([ADR-0009](0009-checkpoints-hub-sync-and-resume.md)).

## Alternatives considered

- **Plain SGD:** transformers train far less reliably.
- **Default Adam beta2 0.999:** slower reaction to the changing gradients of large-batch LM training.
- **Decay on every parameter:** no regularisation gain on biases and LayerNorm parameters, and it can
  hurt.
- **bf16:** not supported by the T4.
- **Larger micro-batch:** estimated 14 GB or more at 8, not tested, and it does not change results.
