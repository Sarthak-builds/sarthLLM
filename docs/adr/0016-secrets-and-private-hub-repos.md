# ADR-0016: Secrets via environment variables only; datasets and checkpoints in private Hub repos

- **Status:** accepted
- **Date:** 2026-11-30

## Context

The project needs three credentials (a Hugging Face token and Kaggle API credentials) across a laptop
and Kaggle sessions, in a public GitHub repository. Tokenized data and checkpoints are large and are
not ready to be public.

## Decision

- Credentials are read from the environment by name: `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`.
  Locally they live in an untracked `.env` (template: `.env.example`); on Kaggle they come from
  Kaggle secrets. They are never written to code, configs, notebooks, logs, docs or the generated
  site data.
- The tokenized dataset (`Sarthakhq/sarthllm-fineweb-edu-1b`) and the checkpoints
  (`Sarthakhq/sarthllm-runs`) are stored in **private** Hugging Face repos until a model card and
  license review are done.
- `scripts/build_site_data.py` publishes only metrics and configs, never tokens or paths to
  secrets. See [`SECURITY.md`](../../SECURITY.md).

## Consequences

- A fresh clone cannot download the shards or checkpoints without access; it can still rebuild the
  data from public FineWeb-Edu with `download_raw` and `build_shards`.
- Public release is a conscious step with its own checklist (model card, license, dataset card).
- Every new script that needs a credential must read it from the environment and fail with a clear
  message when it is missing.

## Alternatives considered

- **Credentials in config files or notebooks:** one mistake publishes them.
- **Public repos from the start:** simpler, but unreviewed artifacts would be released before there
  is a model card or an SFT result worth publishing.
- **A secrets manager:** overkill for three environment variables.
