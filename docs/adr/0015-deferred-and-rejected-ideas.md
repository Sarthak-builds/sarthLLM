# ADR-0015: What we deliberately did not do (yet)

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** M16, section 7 of `docs/designdecisions.md`

## Context

Explicit "no"s are as valuable as "yes"es: they stop the next engineer from "fixing" a gap that was
deliberate. These are the non-obvious omissions.

## Decision

| Idea | Decision | Reason |
|---|---|---|
| KV cache | **Deferred** | Not needed for training; required before the CLI. Generation currently recomputes the whole sequence per token, which is slow on CPU. |
| Train on more data (about 2.5B tokens) | **Deferred** | About 59 more GPU-hours for a modest gain; breaks a fair v1/v2 comparison. |
| Llama-style v2 (RMSNorm, RoPE, GQA, SwiGLU) | **Planned** | After v1 is released, on the same data, for a fair comparison. |
| Fused QKV projection | **Deferred** | Separate layers are more readable; the speed gain is small ([ADR-0007](0007-fused-sdpa-attention.md)). |
| Post-norm layers | **Rejected** | Pre-norm trains deeper stacks more stably ([ADR-0002](0002-gpt2-small-from-scratch.md)). |
| RLHF / PPO | **Rejected** | The model's limit is capability, not style. |
| Continued pretraining on code | **Dropped** | Narrow text tasks suit a 124M model better ([ADR-0011](0011-sft-text-cleanup-editor.md)). |
| Public model release, `sarthllm clean` CLI, Docker image | **Next** | Waiting for a real SFT result. |

## Consequences

- Known limits in the README trace back to this record.
- Each deferred item should get its own ADR when it is picked up (for example "KV cache design").

## Alternatives considered

Each row above is itself the alternative that was not taken now.
