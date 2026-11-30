# ADR-0013: Kaggle runs are a thin notebook over version-controlled code at a pinned tag

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** R11, P5

## Context

Free GPU compute (Kaggle T4) is where training and fine-tuning happen. Notebook cells are hard to
review, test and reproduce, and a result without the exact code that produced it cannot be
reproduced.

## Decision

The notebook (or script) only sets the token from Kaggle secrets, clones the repository **at a git
tag**, installs it, pulls the data and runs one module command (`python -m sarthllm.train.pretrain`
or `python -m sarthllm.sft.train`). All logic lives in `src/sarthllm/` under tests. Tags record which
code produced which model (`run-001` is pending for the base model, `sft-001` is planned). Secrets
are passed by name only: `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` (see
[`SECURITY.md`](../../SECURITY.md)). Step-by-step instructions live in
[`docs/runbooks/`](../runbooks/README.md).

## Consequences

- Runs are reproducible and reviewable; the notebook rarely changes.
- Fixing a bug requires a commit and a new tag before the next Kaggle run, which is slower than
  editing a cell and deliberate.
- Kaggle disk is ephemeral, so every durable artifact must go to the Hub
  ([ADR-0009](0009-checkpoints-hub-sync-and-resume.md)).

## Alternatives considered

- **Logic in notebook cells:** fast to iterate, impossible to test or diff properly.
- **A container image:** Kaggle does not run custom images for free GPU notebooks.
- **Clone `main` unpinned:** a run could silently start on different code after a resume.
