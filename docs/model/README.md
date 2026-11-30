# Model: config, layers, attention, transformer block

The model side is complete. `llm.py` stacks the blocks with token/position embeddings, a final
LayerNorm and a tied output head; `generate.py`, `load.py` and the training loop are implemented,
and the 29-test suite covers shapes, causality, parameter counts and numerical checks.

```
src/sarthllm/model/
├── config.py               SARTHLLM_CONFIG - every hyperparameter in one dict
├── layers.py               LayerNorm, GELU, FeedForward, Residual
├── multi_head_attention.py MultiHeadAttention - one attention block
└── transformer.py          TransformerBlock - attention + FFN with residuals
```

> **Status: complete and tested.** The blocking bugs below were fixed during
> development; the section is kept as a record of what went wrong and why. The
> current model loads the run-001 checkpoint and generates text.

## 1. `SARTHLLM_CONFIG` (`config.py`)

| Key | Value | Meaning / constraint |
| --- | --- | --- |
| `vocab_size` | 50257 | Rows in the token embedding table. Must be `max_token_id + 1` for GPT-2's 50,257 ids. Also must be ≤ 65,536 or the `uint16` shards cannot represent it (see `../data/tokens-and-dataset.md`) |
| `context_length` | 1024 | Tokens per sequence. **Must equal the dataset's `max_length`** |
| `emb_dim` | 768 | Width of every residual stream and every linear layer |
| `n_heads` | 12 | Parallel attention subspaces. `768 / 12 = 64` per head |
| `n_layers` | 12 | Transformer blocks. Used by the future `GPT` class |
| `drop_rate` | 0.0 | Dropout inside attention and after each sublayer |
| `qkv_bias` | `True` | Whether the Q/K/V projections get a bias term |

The two couplings that will bite if forgotten:

- **`context_length` ↔ dataset `max_length`.** The model builds position embeddings for exactly `context_length` positions, so a batch with a different sequence length fails.
- **`context_length` ↔ shard dtype.** `vocab_size` must stay ≤ 65,536 while shards are `uint16`.

**This config is GPT-2 small.** `emb_dim=768`, `n_heads=12`, `n_layers=12`, `vocab_size=50257`,
`context_length=1024` are exactly GPT-2's. The projected parameter count lands at
**124,438,272** (§6), matching GPT-2 small's ~124M.

## 2. `MultiHeadAttention` (`multi_head_attention.py`)

### Why it exists

One token's meaning depends on the tokens around it ("bank" reads differently depending on
what follows). Attention lets every position look at every other position and decide how much
to weight it. Splitting that across several *heads* lets the model learn several kinds of
relationship at once (syntax in one head, coreference in another) instead of forcing one average.

### Construction

```python
mha = MultiHeadAttention(emb_dim=768, num_heads=12, dropout_rate=0.0, qkv_bias=True)
```

- `emb_dim % num_heads != 0` raises `ValueError` immediately rather than failing later inside a `view`. Verified: `MultiHeadAttention(100, 12, ...)` → `ValueError: emb_dim (100) must be divisible by num_heads (12)`.
- `self.head_dim = emb_dim // num_heads` = **64**.
- **Three separate `nn.Linear`** for Q, K and V rather than one fused projection. Simpler to read; costs nothing in parameter count. All three are `emb_dim → emb_dim`, so the head split happens after projection.
- `out_proj` is always `emb_dim → emb_dim` **with** a bias — `qkv_bias` does not apply to it.

### Reshaping: split and merge

```
(B, T, 768)  --view-->       (B, T, 12, 64)  --transpose(1,2)-->  (B, 12, T, 64)
(B, 12, T, 64) --transpose(1,2)-->  (B, T, 12, 64)  --reshape-->  (B, T, 768)
```

- `_split_heads` uses `view` + `transpose`. The transpose puts the head axis where the batch axis belongs, which is what attention kernels expect.
- `_merge_heads` **must use `reshape`, not `view`.** After the transpose the tensor is non-contiguous and `view` refuses it. Verified: `.view()` raises `view size is not compatible with input tensor's size and stride`, while `.reshape()` returns `(1, 8, 768)`. This is the most common bug in hand-written attention.

### Forward pass

```python
queries = self._split_heads(self.W_query(hidden_states))
keys    = self._split_heads(self.W_key(hidden_states))
values  = self._split_heads(self.W_value(hidden_states))

attn_dropout_p = self.dropout_rate if self.training else 0.0
per_head_context = F.scaled_dot_product_attention(
    queries, keys, values, is_causal=True, dropout_p=attn_dropout_p
)
return self.out_proj(self._merge_heads(per_head_context))
```

Two deliberate choices:

- **`F.scaled_dot_product_attention` instead of hand-rolled `softmax(QKᵀ/√d)V`.** PyTorch dispatches to a fused kernel and never materialises the `T × T` score matrix — at `T = 1024` that is 1M floats *per head per sequence*, i.e. 128 MB for a batch of 8. The `1/√d` scaling is handled internally.
- **`is_causal=True` instead of an explicit mask tensor.** Same effect (a token attends only to itself and earlier positions), zero extra memory, no risk of getting the mask orientation backwards.

### The dropout guard

`self.dropout_rate if self.training else 0.0` is not redundant. `dropout_p` is applied
unconditionally by SDPA, so passing `self.dropout_rate` straight through would make
*evaluation* stochastic too. Verified with `dropout_rate=0.5`: in `train()` two forward
passes differ; in `eval()` they are bit-identical.

### Verified behaviour

| Check | Result |
| --- | --- |
| Input / output shape | `(8, 1024, 768)` → `(8, 1024, 768)`, float32 |
| `head_dim` | 64 |
| Parameters (`qkv_bias=True`) | 2,362,368 |
| Causality | perturbing the last token leaves positions `0..T-2` bit-identical (max diff `0.0`); position `T-1` changes (max diff `81.79`) |
| Dropout in `train()` / `eval()` | passes differ / identical |

## 3. `layers.py` — the four building blocks

### `LayerNorm`

Normalises each token's embedding across the feature dimension, then applies a learned scale
and shift.

```python
hidden_fp32 = hidden_states.float()      # stats in fp32 so fp16 does not overflow
variance = hidden_fp32.var(dim=-1, keepdim=True, unbiased=False)
normalized = (hidden_fp32 - mean) / torch.sqrt(variance + self.eps)
return (self.weight * normalized + self.bias).to(hidden_states.dtype)
```

- **Forced to float32 for the statistics.** Under fp16/bf16 autocast a 768-wide vector's variance can overflow or lose precision; normalising in fp32 then casting back is the standard fix.
- `unbiased=False` — matches `nn.LayerNorm`. Verified against `nn.LayerNorm` with copied weights: max abs diff **4.77e-07** on inputs scaled ×50. The math is correct.
- `eps=1e-5` is PyTorch's default too.

### `GELU`

The tanh approximation of the Gaussian Error Linear Unit:

```python
cubic = 0.044715 * x.pow(3)
return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + cubic)))
```

- GPT-2 uses this approximation. `nn.GELU()` defaults to the exact `erf` form instead.
- Verified max abs difference vs exact GELU: **4.73e-04** over inputs scaled to ±3σ. Irrelevant for training, but worth knowing they are not the same function.

### `FeedForward`

Two linears with GELU between, the position-wise part of a transformer block:

```python
nn.Linear(768, 3072) → GELU() → nn.Linear(3072, 768)
```

- `hidden_multiplier=4` is the GPT-2 ratio, so hidden dim = **3072**.
- It mixes across features while attention mixes across positions — the two halves of a block do different jobs.
- Verified: output `(2, 4, 768)`, **4,722,432** parameters. Two thirds of every block's parameters live here, not in attention.

### `Residual`

```python
def forward(self, hidden_states):
    return hidden_states + self.sublayer(hidden_states)
```

The skip connection that lets gradients flow past a sublayer unchanged. Note the order:
`LayerNorm` goes **inside** the `Residual`, so the block is **post-norm** —
`x = x + Dropout(Sublayer(LayerNorm(x)))`. Pre-norm (`x = LayerNorm(x + Sublayer(x))`) is
the other common choice and is generally easier to train at large depth; pick one and stay
consistent.

## 4. `TransformerBlock` (`transformer.py`)

Stacks the two sublayers, each wrapped in its own `Residual`:

```python
self.layers = nn.Sequential(
    Residual(nn.Sequential(LayerNorm(emb_dim), MultiHeadAttention(...), nn.Dropout(dropout_rate))),
    Residual(nn.Sequential(LayerNorm(emb_dim), FeedForward(emb_dim),          nn.Dropout(dropout_rate))),
)
```

Shape of one block: `(B, T, 768) → (B, T, 768)`. Verified with corrected copies:
**7,087,872** parameters.

| Part | Parameters |
| --- | --- |
| `MultiHeadAttention` | 2,362,368 |
| `FeedForward` | 4,722,432 |
| 2 × `LayerNorm` | 3,072 |
| `Residual` / `nn.Dropout` | 0 (no parameters) |
| **Total per block** | **7,087,872** |

`nn.Sequential` means there is nothing to write in `forward` beyond `return self.layers(x)` —
but see §5, that `forward` does not exist yet.

## 5. Bugs found during development (all fixed)

Three bugs once stopped the model from running. They are listed here as a record; all are fixed and covered by tests.

| # | File | Bug | Effect |
| --- | --- | --- | --- |
| 1 | `layers.py:10,18` | `__init__` sets `self.weights`, `forward` reads `self.weight` | `AttributeError: 'LayerNorm' object has no attribute 'weight'` |
| 2 | `layers.py:42` | `def __init___` — **three** trailing underscores | `TypeError: Residual.__init__() takes 1 positional argument but 2 were given` |
| 3 | `transformer.py:11` | reads `SARTHLLM_CONFIG["dropout_rate"]`, config has `drop_rate` | `KeyError: 'dropout_rate'` |

Plus one more that is not an exception but still blocks use:

| # | File | Bug | Effect |
| --- | --- | --- | --- |
| 4 | `transformer.py` | **no `forward` method** | the `nn.Sequential` is built but never executed; the block cannot be called |

Fixes are one-liners: rename `weights` → `weight` (or vice versa), `__init___` → `__init__`,
`dropout_rate` → `drop_rate` in the config lookup, and add `forward` returning `self.layers(x)`.

## 6. Parameter budget

With `n_layers=12`, untied embeddings:

| Part | Parameters |
| --- | --- |
| Token embedding (50257 × 768) | 38,597,376 |
| Position embedding (1024 × 768) | 786,432 |
| 12 × `TransformerBlock` | 85,054,464 |
| **Total** | **124,438,272** |

That is GPT-2 small's ~124M, which is the point: the config reproduces that architecture.

## 7. Smaller issues

- `transformer.py:8` — the parameter is named `SARTHLLM_CONFIG`, shadowing the module-level import. Use `cfg` or `config` for the parameter.
- `transformer.py:4` — imports `GELU` but never uses it (it is reached through `FeedForward`). Ruff `F401`.
- `layers.py:1-2` — `import math` before `import torch` breaks isort ordering (Ruff `I001`).
- `layers.py:7` — `eps= 1e-5` has a stray space after `=`.
- `layers.py:31` — placeholder comment left in: `# notes dekho for reference of this.`
- `Residual` and `FeedForward` store nothing beyond their submodules, so they are fine as-is, but `LayerNorm` should probably be renamed to use `weight`/`bias` to match `nn.LayerNorm`'s state dict keys (which also lets `load_state_dict` from a `nn.LayerNorm` work directly).

## 8. Implemented, and what remains

- `SarthLLM` (in `llm.py`): token + position embeddings, 12 blocks, final LayerNorm, tied LM head.
  Actual parameter count: **124,439,808** (the earlier 124,438,272 figure was an untied estimate).
- Tied embeddings are implemented with `std=0.02` initialization; step-1 loss was 10.954, close to
  `ln(50,257) = 10.82`.
- Loss, AdamW, warmup + cosine, gradient accumulation, fp16/GradScaler, evaluation and
  checkpoint/resume are implemented in `train/`.
- `generate.py` supports greedy, temperature and top-k decoding with an EOS stop.
- 29 pytest tests cover shapes, causal masking, LayerNorm/GELU numerics, parameter counts, data
  windows, splits, checkpoints, tokenizer, SFT masks/noise and metrics.
- **Still missing:** a KV cache. Every forward recomputes the whole prefix, which is fine for
  training and evaluation but makes long CPU generation slow.

## 9. Elsewhere

- `scripts/check_loader.py` now imports `Sarthllm_Dataset` and runs as a manual data check.
- The repo root now has a full README with results, quickstart, frontend and tests.
