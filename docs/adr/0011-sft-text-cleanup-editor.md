# ADR-0011: Instruction-tune a narrow text-cleanup editor on synthetic corruption

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** see `docs/instruction_tuning.md`

## Context

The base model writes fluent but factually unreliable text, so a general assistant would be
dishonest. We still want an instruction-tuned model, trained within one T4 and with no labelling
budget or licensing work.

## Decision

SFT produces **one multi-task text-cleanup model** (the "SarthLLM Editor"). Tasks: `punctuation`,
`typos`, `spacing`, `combined` and `identity`. Training pairs are generated, not collected: clean
FineWeb-Edu chunks (20-120 words, sentence aligned) are corrupted by seeded noise functions whose
ranges live in `configs/sft.yaml`. The mix is 20/20/20/35/5%, with sizes 100,000 train, 500
validation and 2,000 test per task. Test chunks come from the pretraining **test** windows so
evaluation text is never memorised.

`identity` examples (already clean input, unchanged output) teach the model not to over-edit.
Evaluation uses exact match, character error rate, over-edit rate, number preservation and failure
rate, always reported next to a copy-input baseline and a rule-based baseline.

## Consequences

- Copy-heavy tasks are learnable at 124M parameters; open-ended Q&A is not. Wrong answers are cheap
  and checkable.
- Data is free, fully versioned (task, noise parameters, seed per example) and reproducible.
- Synthetic noise is not real noise. A 20-text hand-collected real-world check is part of the plan.
- The model may rewrite names, numbers or technical terms; number preservation and the planned CLI
  diff watch this.
- English only. Out of scope: chat, factual Q&A, reasoning, code, RLHF.
- Results are **pending**: only a 2-step smoke run has been done (see
  [`docs/instruction_tuning.md`](../instruction_tuning.md)).

## Alternatives considered

- **General instruction-following (Alpaca-style data):** the base model's knowledge cannot support it.
- **Human-labelled or LLM-generated data:** cost, licensing and drift from the stated task.
- **RLHF/PPO:** the limit is capability, not style.
- **One model per task:** simpler to evaluate but multiplies training cost; multi-task mixing is an
  ablation we will measure.
