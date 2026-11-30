# ADR-0012: Alpaca-style prompt, response-only loss, warm start from `best.pt`

- **Status:** accepted
- **Date:** 2026-11-30

## Context

The model must learn to output only the cleaned text and then stop. The prompt format is baked into
every SFT example and later into the CLI, so it is costly to change after data generation.

## Decision

- Prompt: the Alpaca template from the book (Chapter 7) with `### Instruction:`, `### Input:` and
  `### Response:` sections. Each task has 5-10 paraphrased instructions so the model does not depend
  on one wording.
- The response ends with `<|endoftext|>`; this is how the model learns to stop.
- **Loss is computed on response tokens only.** Prompt tokens are masked with `ignore_index = -100`.
- Each example must fit in 1,024 tokens; inputs are at most 160 tokens, and the planned CLI splits long
  documents into sentence-aligned chunks.
- Training **warm-starts from the pretrained `best.pt`** with a fresh optimizer, full fine-tuning,
  peak learning rate 5e-5 (5% warmup, cosine to 10%), about 32 sequences per step with dynamic
  padding, fp16. It reuses the pretraining optimizer, schedule and checkpoint helpers.
- Decoding is greedy, stops at `<|endoftext|>`, with a maximum length of 1.3 x input length + 20.

## Consequences

- The model is not rewarded for reproducing the prompt, which would dominate the loss on copy tasks.
- Changing the template invalidates generated data and any trained weights.
- Full fine-tuning at 124M fits a T4 in roughly 1-1.5 hours; no adapter library is needed.
- Hub sync and resume for the scaled run reuse the pretraining helpers
  ([ADR-0009](0009-checkpoints-hub-sync-and-resume.md)).

## Alternatives considered

- **Loss on the whole sequence:** wastes capacity learning to copy instructions.
- **A custom minimal format:** loses alignment with the book and with common SFT tooling.
- **LoRA:** unnecessary for a 124M model on a T4.
