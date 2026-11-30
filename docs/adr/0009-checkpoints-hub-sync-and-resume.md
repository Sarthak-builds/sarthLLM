# ADR-0009: Atomic checkpoints, Hugging Face Hub sync and strict resume

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** R1-R10

## Context

A Kaggle session lasts about 9 hours and its disk disappears afterwards, yet the run needs about 14.5
hours. Training must survive session limits, preemption, network errors and Ctrl+C without silently
changing the experiment.

## Decision

- A **checkpoint** holds model, optimizer, gradient scaler, step, tokens seen, best test loss and both
  configs. It is saved atomically (temporary file + rename); the two newest are kept; loading tries
  the newest first and falls back to the older one.
- `hub_sync.py` uploads the newest checkpoint about every 60 minutes and at session end to a private
  Hub model repo (`runs` repo), and the next session pulls it. Failed network calls retry after 5, 10
  and 20 seconds.
- **Pull fails loudly, push never does:** a bad or read-only token stops the run at startup; a failed
  mid-run upload only warns.
- **Safe uploads:** upload first, delete old files after, never overwrite a newer remote checkpoint,
  squash repository history afterwards.
- The run stops itself at `max_runtime_minutes` (500). SIGTERM and Ctrl+C take the same save-and-exit
  path. The step counter is incremented immediately after `scaler.update()`.
- **Locked settings on resume:** `max_tokens`, `test_ratio`, `tokens_per_step`, `max_steps`, `peak_lr`,
  `min_lr`, `warmup_steps`, `weight_decay`, `seed` and the model config must not change.
  `micro_batch_size`, time limits and upload timing may.
- Config overrides (`--set key=value`) are converted to the YAML default's type; unknown keys are an
  error.

## Consequences

- A 14.5-hour run completed over two sessions (steps 0-1,045 and 1,045-1,888) with an exact continuation.
- Resume refuses to continue a different experiment, at the cost of occasional "why will it not start"
  moments that are deliberate.
- Checkpoints (about 1.5 GB each with optimizer state) require a private Hub repo and an `HF_TOKEN`
  with write access.
- The Hub repo is a single point of failure for continuity; local `best.pt` is kept as the release
  candidate.

## Alternatives considered

- **Kaggle output datasets as storage:** awkward to resume from automatically.
- **Save weights only:** the optimizer state is part of training state; dropping it causes a visible
  loss bump after resume.
- **Fail the run on any upload error:** would throw away hours of progress for a transient error.
