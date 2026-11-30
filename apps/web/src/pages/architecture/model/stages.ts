// Pure model description: every number is derived from the training config so the page
// cannot drift from the code. Cross-checked against `model.parameters` in project.json.

export interface ModelConfig {
  vocab: number
  ctx: number
  emb: number
  heads: number
  layers: number
  headDim: number
  ffHidden: number
  dropRate: number
  qkvBias: boolean
}

export function toModelConfig(raw: Record<string, number | boolean>): ModelConfig {
  const emb = Number(raw.emb_dim)
  const heads = Number(raw.n_heads)
  return {
    vocab: Number(raw.vocab_size),
    ctx: Number(raw.context_length),
    emb,
    heads,
    layers: Number(raw.n_layers),
    headDim: emb / heads,
    ffHidden: emb * 4,
    dropRate: Number(raw.drop_rate),
    qkvBias: Boolean(raw.qkv_bias),
  }
}

export interface ParamCounts {
  tokenEmbedding: number
  positionEmbedding: number
  layerNorm: number
  attention: number
  feedForward: number
  block: number
  allBlocks: number
  finalNorm: number
  total: number
  untiedExtra: number
}

export function countParams(c: ModelConfig): ParamCounts {
  const { emb, ffHidden, vocab, ctx, layers } = c
  const tokenEmbedding = vocab * emb
  const positionEmbedding = ctx * emb
  const layerNorm = 2 * emb
  const qkv = 3 * (emb * emb + (c.qkvBias ? emb : 0))
  const attention = qkv + emb * emb + emb
  const feedForward = emb * ffHidden + ffHidden + ffHidden * emb + emb
  const block = 2 * layerNorm + attention + feedForward
  const allBlocks = layers * block
  const finalNorm = layerNorm
  return {
    tokenEmbedding,
    positionEmbedding,
    layerNorm,
    attention,
    feedForward,
    block,
    allBlocks,
    finalNorm,
    total: tokenEmbedding + positionEmbedding + allBlocks + finalNorm,
    untiedExtra: vocab * emb,
  }
}

export type StageId =
  | 'input'
  | 'tok-emb'
  | 'pos-emb'
  | 'embed-sum'
  | 'block'
  | 'ln1'
  | 'attn'
  | 'res1'
  | 'ln2'
  | 'ff'
  | 'res2'
  | 'final-ln'
  | 'head'
  | 'softmax'

export interface Shape {
  /** Symbolic form, e.g. `B×T×768`. */
  sym: string
  dims: (t: number) => number[]
  dtype: string
}

export interface Stage {
  id: StageId
  label: string
  short: string
  parent?: 'block'
  does: string
  why: string
  input: Shape
  output: Shape
  /** Parameters in ONE instance of this stage; null when the stage has none. */
  params: number | null
  paramNote?: string
  source: string
  steps?: string[]
}

const f32 = 'float32'
const n = (v: number) => v.toLocaleString('en-US')

export function buildStages(c: ModelConfig, p: ParamCounts): Stage[] {
  const bt = (last: number): Shape => ({
    sym: `B×T×${last}`,
    dims: (t) => [1, t, last],
    dtype: f32,
  })
  const ids: Shape = { sym: 'B×T', dims: (t) => [1, t], dtype: 'int64' }
  const hs = bt(c.emb)
  const M = 'src/sarthllm/model/'
  return [
    {
      id: 'input',
      label: 'Input token ids',
      short: `B×T integers in [0, ${n(c.vocab)})`,
      does: `Text is split into GPT-2 BPE tokens and each token becomes an integer id. The model receives a batch of B sequences, each T ids long (T ≤ ${n(c.ctx)}).`,
      why: `Neural networks work on numbers, not strings. BPE keeps the vocabulary small (${n(c.vocab)} ids) while still covering any text, including rare words and numbers.`,
      input: ids,
      output: ids,
      params: null,
      source: `${M}llm.py (SarthLLM.forward)`,
    },
    {
      id: 'tok-emb',
      label: 'Token embedding',
      short: `${n(c.vocab)}×${c.emb} lookup`,
      does: `Looks up row i of a ${n(c.vocab)}×${c.emb} table for every id i, giving each token a learned ${c.emb}-dim vector.`,
      why: 'A lookup table lets similar tokens learn similar vectors. It is the largest single tensor in the model, and the output head reuses it (weight tying).',
      input: ids,
      output: hs,
      params: p.tokenEmbedding,
      paramNote: 'Also serves as the output head (tied weights).',
      source: `${M}llm.py (nn.Embedding tok_emb)`,
    },
    {
      id: 'pos-emb',
      label: 'Position embedding',
      short: `${n(c.ctx)}×${c.emb} lookup`,
      does: `Looks up a learned vector for positions 0…T−1 from a ${n(c.ctx)}×${c.emb} table. Same vectors for every sequence in the batch.`,
      why: `Attention itself is order-blind, so the model must be told where each token sits. GPT-2 uses learned absolute positions, which is why the context is capped at ${n(c.ctx)}.`,
      input: { sym: 'T', dims: (t) => [t], dtype: 'int64' },
      output: { sym: `T×${c.emb}`, dims: (t) => [t, c.emb], dtype: f32 },
      params: p.positionEmbedding,
      source: `${M}llm.py (nn.Embedding pos_emb)`,
    },
    {
      id: 'embed-sum',
      label: 'Add + dropout',
      short: 'token + position',
      does: 'Adds the token and position vectors element-wise (position broadcast over the batch), then applies dropout.',
      why: `Summing keeps the width at ${c.emb} so the residual stream stays one fixed size. Dropout rate is ${c.dropRate} in this run, ${c.dropRate === 0 ? 'so it is a no-op.' : 'applied only during training.'}`,
      input: hs,
      output: hs,
      params: 0,
      source: `${M}llm.py (drop_emb)`,
    },
    {
      id: 'block',
      label: `Transformer block ×${c.layers}`,
      short: `${c.layers} identical pre-LN blocks`,
      does: `The core of the model: ${c.layers} identical blocks run one after another. Each block reads the residual stream, lets tokens exchange information (attention), then lets each token think on its own (feed-forward). Expand it to see inside.`,
      why: 'Stacking blocks builds up progressively more abstract features. Every block has the same shape in and out, so depth is just a loop.',
      input: hs,
      output: hs,
      params: p.block,
      paramNote: `Per block. All ${c.layers} blocks: ${n(p.allBlocks)}.`,
      source: `${M}transformer.py (TransformerBlock)`,
    },
    {
      id: 'ln1',
      label: 'LayerNorm 1',
      short: 'normalize each token',
      parent: 'block',
      does: `Normalizes each token vector to zero mean and unit variance across its ${c.emb} features, then applies a learned scale and shift. Statistics are computed in float32.`,
      why: 'Keeps activations in a stable range so deep stacks train. Pre-LN (norm before the sublayer, not after) gives cleaner gradient flow along the residual path.',
      input: hs,
      output: hs,
      params: p.layerNorm,
      paramNote: `${c.emb} scale + ${c.emb} shift. eps = 1e-5.`,
      source: `${M}layers.py (LayerNorm)`,
    },
    {
      id: 'attn',
      label: 'Multi-head causal attention',
      short: `${c.heads} heads × ${c.headDim} dims`,
      parent: 'block',
      does: `Every token builds a query, key and value. Each of ${c.heads} heads compares its queries to the keys of earlier tokens, turns the scores into weights, and mixes the values. Head outputs are concatenated and projected back.`,
      why: 'Different heads can track different relationships (syntax, repetition, long-range references) in parallel. The causal mask means a token never sees the future, which is what makes next-token training valid.',
      input: hs,
      output: hs,
      params: p.attention,
      paramNote: `Q,K,V: 3×(${c.emb}×${c.emb}${c.qkvBias ? ` + ${c.emb} bias` : ''}); out_proj: ${c.emb}×${c.emb} + ${c.emb}.`,
      source: `${M}multi_head_attention.py (MultiHeadAttention)`,
      steps: [
        `Q, K, V projections: ${c.emb}→${c.emb} each (B×T×${c.emb})`,
        `Split into ${c.heads} heads of ${c.headDim}: B×${c.heads}×T×${c.headDim}`,
        `Scaled dot-product: softmax(QKᵀ/√${c.headDim}) with causal mask, times V`,
        `Concatenate heads back to B×T×${c.emb}`,
        `out_proj: ${c.emb}→${c.emb}`,
      ],
    },
    {
      id: 'res1',
      label: 'Residual add 1',
      short: 'x + attention(x)',
      parent: 'block',
      does: 'Adds the attention output back onto the block input: x = x + MHA(LN(x)).',
      why: `The skip connection gives gradients a direct path through all ${c.layers} blocks and lets each sublayer learn a small correction rather than a whole new representation.`,
      input: hs,
      output: hs,
      params: 0,
      source: `${M}layers.py (Residual)`,
    },
    {
      id: 'ln2',
      label: 'LayerNorm 2',
      short: 'normalize again',
      parent: 'block',
      does: 'Same operation as LayerNorm 1, with its own learned scale and shift, before the feed-forward network.',
      why: 'Each sublayer gets its own normalization so it sees well-scaled input regardless of what the previous sublayer wrote to the stream.',
      input: hs,
      output: hs,
      params: p.layerNorm,
      source: `${M}layers.py (LayerNorm)`,
    },
    {
      id: 'ff',
      label: 'Feed-forward (MLP)',
      short: `${c.emb}→${c.ffHidden}→${c.emb}, GELU`,
      parent: 'block',
      does: `Applied to each token independently: expand ${c.emb}→${c.ffHidden}, apply tanh-approximated GELU, project ${c.ffHidden}→${c.emb}.`,
      why: 'Attention moves information between tokens; the MLP transforms it per token. The 4× wider hidden layer gives the model room for nonlinear feature computation and holds most of its stored knowledge.',
      input: hs,
      output: hs,
      params: p.feedForward,
      paramNote: `${c.emb}×${c.ffHidden} + ${c.ffHidden}, then ${c.ffHidden}×${c.emb} + ${c.emb}.`,
      source: `${M}layers.py (FeedForward, GELU)`,
      steps: [
        `Linear ${c.emb}→${c.ffHidden}: B×T×${c.ffHidden}`,
        'GELU (tanh approximation)',
        `Linear ${c.ffHidden}→${c.emb}: B×T×${c.emb}`,
      ],
    },
    {
      id: 'res2',
      label: 'Residual add 2',
      short: 'x + ff(x)',
      parent: 'block',
      does: 'Adds the feed-forward output back onto the stream: x = x + FF(LN(x)). The result feeds the next block.',
      why: 'Same reason as the first skip connection: each block only refines the stream, so deep stacks stay trainable.',
      input: hs,
      output: hs,
      params: 0,
      source: `${M}transformer.py (TransformerBlock)`,
    },
    {
      id: 'final-ln',
      label: 'Final LayerNorm',
      short: 'before the head',
      does: 'One last LayerNorm over the stream leaving the final block.',
      why: 'With pre-LN blocks the residual stream is never normalized on its own, so a final norm is needed before projecting to vocabulary scores.',
      input: hs,
      output: hs,
      params: p.finalNorm,
      source: `${M}llm.py (final_norm)`,
    },
    {
      id: 'head',
      label: 'Output head (tied)',
      short: `${c.emb}→${n(c.vocab)}, no bias`,
      does: `Projects every ${c.emb}-dim vector to ${n(c.vocab)} scores (logits), one per vocabulary token. The weight matrix is the token embedding table itself.`,
      why: `Weight tying means "which token does this vector look like?" uses the same table as "what vector is this token?". It saves ${n(p.untiedExtra)} parameters and tends to help small models.`,
      input: hs,
      output: bt(c.vocab),
      params: 0,
      paramNote: `0 new parameters: shares the ${n(p.tokenEmbedding)} of the token embedding.`,
      source: `${M}llm.py (out_head.weight = tok_emb.weight)`,
    },
    {
      id: 'softmax',
      label: 'Softmax → next token',
      short: 'probabilities over vocab',
      does: 'Only the last position matters when generating. Its logits go through softmax (optionally with temperature and top-k) to give a probability for each possible next token; one is picked and appended.',
      why: 'Training applies cross-entropy to every position at once (each predicts the token after it), which is why one sequence yields T training examples.',
      input: bt(c.vocab),
      output: { sym: `B×${c.vocab}`, dims: () => [1, c.vocab], dtype: f32 },
      params: null,
      source: `${M}generate.py`,
    },
  ]
}

export const formatShape = (s: Shape, t: number) => `(${s.dims(t).join(', ')})`
export const fmt = n
