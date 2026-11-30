# ADR-0007: Separate Q/K/V layers with fused `scaled_dot_product_attention`

- **Status:** accepted
- **Date:** 2026-11-30
- **Legacy ids:** M6-M9

## Context

Attention is the memory hot spot of the model. A hand-written implementation materialises a
1,024 x 1,024 score matrix for every head, which is wasteful on a 16 GB T4. At the same time the
project values code that can be read next to the book.

## Decision

- Queries, keys and values use three separate `Linear` layers (`W_query`, `W_key`, `W_value`), with
  12 heads of 64 dimensions and an output projection.
- The attention computation itself uses PyTorch's fused `scaled_dot_product_attention` with
  `is_causal=True`. The causal mask and the 1/sqrt(64) scaling are handled inside the kernel.
- A hand-written masked-softmax version was used during development to check the fused result and is
  not used for training.

## Consequences

- The same mathematics with tiled computation and no stored full score matrix, so micro-batch 4 peaks
  at about 8.3 GB.
- Individual attention scores are not visible in the code. Visualising attention would need a separate
  hand-written path.
- Three small matmuls instead of one fused QKV matmul: slightly slower, noticeably more readable.

## Alternatives considered

- **Hand-written masked softmax for training:** clearer, but slower and more memory-hungry on a T4.
- **Fused QKV projection:** small speed gain, deferred in favour of clarity.
