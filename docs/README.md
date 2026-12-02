# SarthLLM documentation

Start with the [project README](../README.md) for the overview and quickstart.

## Understand the system

| Document | What it covers |
|---|---|
| [`architecture.md`](architecture.md) | System diagram, pipeline end to end, how each part works |
| [`project-structure.md`](project-structure.md) | Annotated tree of the whole monorepo |
| [`../GLOSSARY.md`](../GLOSSARY.md) | The project's vocabulary (use these terms) |
| [`adr/`](adr/README.md) | Architecture decision records: why things are the way they are |
| [`designdecisions.md`](designdecisions.md) | Legacy index mapping old `D*/M*/T*` ids to ADRs ([long form](designdecisions-detail.md)) |

## Model, data and results

| Document | What it covers |
|---|---|
| [`model/README.md`](model/README.md) | Model code walkthrough |
| [`data/data.md`](data/data.md), [`data/tokens-and-dataset.md`](data/tokens-and-dataset.md) | Data pipeline, tokens, shards and windows |
| [`metadata.md`](metadata.md) | Exact settings, logs and results of run-001 |
| [`evaluation_review.md`](evaluation_review.md) | Critical review of the evaluation |
| [`instruction_tuning.md`](instruction_tuning.md) | SFT design and first results for the text-cleanup Editor |

## Operate and contribute

| Document | What it covers |
|---|---|
| [`getting-started.md`](getting-started.md) | Run your own copy: three setups, env vars, weights, live links |
| [`commands.md`](commands.md) | Every command: setup, web, Docker, data, training, Kaggle, publishing |
| [`runbooks/`](runbooks/README.md) | Operational procedures, including training on Kaggle |
| [`01-python-setup/README.md`](01-python-setup/README.md) | Local Python environment with `uv` |
| [`scripts/README.md`](scripts/README.md) | Reference for the `scripts/` folder |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | Development workflow, checks, how to write an ADR |
| [`../SECURITY.md`](../SECURITY.md) | Secrets policy and how to report problems |

## Conventions

- Numbers in docs come from `artifacts/eval/*.json` and `configs/*.yaml`; when a document and the
  generated site data disagree, regenerate the site data and fix the document.
- Estimates are labelled "estimate". Subset evaluations are labelled as subsets.
- Secrets are named, never written out.
