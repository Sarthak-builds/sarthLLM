# Architecture Decision Records

Each ADR records one decision that is hard to reverse, surprising without context, and a real
trade-off. The format is [MADR](https://adr.github.io/madr/)-style: Status, Context, Decision,
Consequences, Alternatives. Start from [`0000-template.md`](0000-template.md).

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-monorepo-python-plus-web.md) | Light monorepo: Python at the root, web app in `apps/web` | accepted |
| [0002](0002-gpt2-small-from-scratch.md) | GPT-2 small architecture written from scratch | accepted |
| [0003](0003-data-source-and-token-budget.md) | FineWeb-Edu `sample-10BT`, 500M-token budget, one epoch | accepted |
| [0004](0004-tokenizer-and-uint16-shards.md) | GPT-2 BPE tokenizer and `uint16` shards with a manifest | accepted |
| [0005](0005-crash-safe-resumable-data-pipeline.md) | Atomic writes and a resume pointer in the data pipeline | accepted |
| [0006](0006-windows-and-fixed-seed-split.md) | Non-overlapping windows and a fixed-seed split | accepted |
| [0007](0007-fused-sdpa-attention.md) | Separate Q/K/V layers with fused SDPA attention | accepted |
| [0008](0008-training-recipe.md) | AdamW, warmup + cosine, gradient accumulation, fp16 | accepted |
| [0009](0009-checkpoints-hub-sync-and-resume.md) | Atomic checkpoints, Hub sync, strict resume | accepted |
| [0010](0010-evaluation-strategy.md) | Held-out loss, HellaSwag and read samples | accepted |
| [0011](0011-sft-text-cleanup-editor.md) | Narrow text-cleanup editor on synthetic corruption | accepted |
| [0012](0012-sft-prompt-format-and-loss-mask.md) | Alpaca prompt, response-only loss, warm start | accepted |
| [0013](0013-thin-notebook-pinned-tag.md) | Thin Kaggle notebook over code at a pinned tag | accepted |
| [0014](0014-web-stack-and-generated-data.md) | Vite + React + shadcn web app fed by generated JSON | accepted |
| [0015](0015-deferred-and-rejected-ideas.md) | What we deliberately did not do (yet) | accepted |
| [0016](0016-secrets-and-private-hub-repos.md) | Secrets via environment; private Hub repos | accepted |
| [0017](0017-docker-and-ci-quality-gates.md) | CPU Docker image for the dashboard; CI quality gates | accepted |
| [0018](0018-split-deployment.md) | Static dashboard on Vercel, model API on a Hugging Face Space | accepted |
| [0019](0019-local-model-behind-a-tunnel.md) | Model on the maintainer's PC behind a Cloudflare quick tunnel | accepted |
| [0020](0020-continued-pretraining-and-editor-guard.md) | Continue pretraining on unseen shards; guard the Editor | accepted |

The previous single-file catalogue lives on as [`../designdecisions.md`](../designdecisions.md)
(legacy index) and [`../designdecisions-detail.md`](../designdecisions-detail.md).
