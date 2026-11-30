# SarthLLM: design decisions (legacy index)

Design decisions are now recorded as **Architecture Decision Records** in [`docs/adr/`](adr/README.md).
The original long-form catalogue (what / why / trade-off for every `D*`, `M*`, `T*`, `R*`, `E*`, `P*`
entry, plus a rejected-ideas table) is preserved in [`designdecisions-detail.md`](designdecisions-detail.md).
Old links and ids keep working through this table.

| Legacy ids | Topic | ADR |
|---|---|---|
| D1, D2, D9, D14 | Data source, token budget, one epoch | [ADR-0003](adr/0003-data-source-and-token-budget.md) |
| D3-D6, D10 | Tokenizer, `uint16` shards, manifest, `TokenShards` | [ADR-0004](adr/0004-tokenizer-and-uint16-shards.md) |
| D7, D8 | Atomic writes, resume pointer | [ADR-0005](adr/0005-crash-safe-resumable-data-pipeline.md) |
| D11-D13, D15, D16, T13 | Windows, seeded split, exact resume order | [ADR-0006](adr/0006-windows-and-fixed-seed-split.md) |
| M1-M5, M10-M15 | GPT-2 small architecture | [ADR-0002](adr/0002-gpt2-small-from-scratch.md) |
| M6-M9 | Attention and fused SDPA | [ADR-0007](adr/0007-fused-sdpa-attention.md) |
| T1-T16 | Training recipe | [ADR-0008](adr/0008-training-recipe.md) |
| R1-R10 | Checkpoints, Hub sync, resume | [ADR-0009](adr/0009-checkpoints-hub-sync-and-resume.md) |
| R11, P5 | Thin notebook, pinned tags | [ADR-0013](adr/0013-thin-notebook-pinned-tag.md) |
| E1-E3, T12 | Evaluation | [ADR-0010](adr/0010-evaluation-strategy.md) |
| M16, section 7 | Deferred and rejected ideas | [ADR-0015](adr/0015-deferred-and-rejected-ideas.md) |
| P1-P4 | `uv`, `src/` layout, separation of concerns | [ADR-0001](adr/0001-monorepo-python-plus-web.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md) |
| Section 8 | Glossary | [`GLOSSARY.md`](../GLOSSARY.md) |

New decisions get a new ADR (copy [`adr/0000-template.md`](adr/0000-template.md)); do not add
entries here.
