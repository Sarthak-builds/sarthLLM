# ADR-0002: GPT-2 small architecture, written from scratch

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** M1-M5, M10-M15 in `docs/designdecisions.md`

## Context

The goal is a model small enough to train on one free Kaggle T4 (16 GB, no bf16) and simple enough
that every line can be read and explained. The project follows Sebastian Raschka's *Build a Large
Language Model (From Scratch)*. A well-known reference also lets us compare against published numbers.

## Decision

We implement the GPT-2 small shape ourselves in PyTorch: decoder-only causal transformer, 12 layers,
12 heads, 768 dimensions, 1,024 context, vocabulary 50,257, GELU feed-forward (768 → 3,072 → 768),
learned absolute position embeddings, **pre-norm** LayerNorm with a final norm, residual connections
around both sublayers, dropout 0.0, `qkv_bias=True`, and **weight tying** between the token embedding
and the output head. Embeddings are initialised with standard deviation 0.02. The total is
**124,439,808 parameters**. The model shape lives only in `src/sarthllm/model/config.py`.

## Consequences

- The layout matches GPT-2 (biases included), so OpenAI weights and Hugging Face export need no
  special case.
- Weight tying saves 38.6M parameters (163M → 124M). The 0.02 initialisation is required for tying to
  start near the ideal loss; we measured 10.954 at step 1 against ln(50,257) = 10.82.
- Learned absolute positions cap the model at 1,024 tokens and cannot extrapolate.
- Dropout 0.0 is right for one pass over fresh data but must be raised for small-dataset SFT runs.
- There is no KV cache yet (see [ADR-0015](0015-deferred-and-rejected-ideas.md)).

## Alternatives considered

- **Post-norm (original 2017 layout):** more fragile in a 12-layer stack and needs careful warmup.
- **Llama-style blocks (RMSNorm, RoPE, GQA, SwiGLU):** better, but it would cost the book alignment
  and GPT-2 compatibility. Planned as a v2 on the same data for a fair comparison.
- **Loading a pretrained GPT-2:** defeats the purpose of building and training it ourselves.
- **A larger model:** does not fit the free compute budget.
