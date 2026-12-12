export const fmt = (n: number) => n.toLocaleString('en-US')
export const pct = (n: number, digits = 1) => `${(Number.isFinite(n) ? n * 100 : 0).toFixed(digits)}%`
export const pctFloor = (n: number) => `${Math.floor(n * 100)}%`

export interface ShardUse {
  file: string
  tokens: number
  used: number
  usedFirst: number // part of `used` read by the first run; the rest was read by run 2
  state: 'full' | 'partial' | 'unused'
}

/**
 * Walk shards in order and mark how much of the token budget each one consumed.
 * With `firstRun` set, `used` is the total and `usedFirst` the part read by the first run (the rest is run 2).
 */
export function shardUsage(shards: { file: string; tokens: number }[], budget: number, firstRun = budget): ShardUse[] {
  let left = budget
  let leftFirst = Math.min(firstRun, budget)
  return shards.map((s) => {
    const used = Math.max(0, Math.min(s.tokens, left))
    left -= used
    const usedFirst = Math.max(0, Math.min(s.tokens, leftFirst))
    leftFirst -= usedFirst
    const state = used <= 0 ? 'unused' : used >= s.tokens ? 'full' : 'partial'
    return { ...s, used, usedFirst, state }
  })
}

export type DiffPart = { text: string; changed: boolean }

/** Word-level LCS diff; returns the parts of `b` annotated with whether they differ from `a`. */
export function diffTarget(a: string, b: string): DiffPart[] {
  const x = a.split(/(\s+)/).filter(Boolean)
  const y = b.split(/(\s+)/).filter(Boolean)
  const dp = Array.from({ length: x.length + 1 }, () => new Array<number>(y.length + 1).fill(0))
  for (let i = x.length - 1; i >= 0; i--)
    for (let j = y.length - 1; j >= 0; j--)
      dp[i][j] = x[i] === y[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1])
  const common = new Set<number>()
  let i = 0
  let j = 0
  while (i < x.length && j < y.length) {
    if (x[i] === y[j]) {
      common.add(j)
      i++
      j++
    } else if (dp[i + 1][j] >= dp[i][j + 1]) i++
    else j++
  }
  return y.map((text, k) => ({ text, changed: !common.has(k) && text.trim() !== '' }))
}

export const CONFIG_DOCS: Record<string, string> = {
  dataset: 'Hugging Face dataset the text comes from.',
  raw_prefix: 'Folder inside the dataset repo that holds the parquet files.',
  raw_files: 'How many parquet files were downloaded.',
  raw_dir: 'Local folder for the downloaded parquet files.',
  text_field: 'Column in each parquet row that contains the document text.',
  out_dir: 'Where the tokenized shards and meta.json are written.',
  shard_tokens: 'Target number of tokens per .bin shard file.',
  target_tokens: 'Stop building once this many tokens are written.',
  min_chars: 'Documents shorter than this are dropped.',
  batch_docs: 'Documents tokenized per batch.',
  num_threads: 'Worker threads used for tokenization.',
}

export const SFT_TASK_DOCS: Record<
  string,
  { label: string; blurb: string; input: string; target: string }
> = {
  punctuation: {
    label: 'Punctuation',
    blurb: 'Lowercased and/or punctuation removed.',
    input: 'the moon orbits the earth about every 27 days it also spins once in that time',
    target: 'The moon orbits the Earth about every 27 days. It also spins once in that time.',
  },
  typos: {
    label: 'Typos',
    blurb: 'Character swaps, deletes, inserts and keyboard-neighbour slips.',
    input: 'Plants nede sunlight, watre and carbon dioixde to make food.',
    target: 'Plants need sunlight, water and carbon dioxide to make food.',
  },
  spacing: {
    label: 'Spacing',
    blurb: 'Merged or split words, double spaces, hard line breaks.',
    input: 'Rivers carry  sediment to the\nsea, where it set tles on the floor.',
    target: 'Rivers carry sediment to the sea, where it settles on the floor.',
  },
  combined: {
    label: 'Combined',
    blurb: 'Two or three corruptions stacked on the same text.',
    input: 'volcanos erupt when magam rises thru crackss in the earths crust',
    target: "Volcanoes erupt when magma rises through cracks in the Earth's crust.",
  },
  identity: {
    label: 'Identity',
    blurb: 'Already-clean text that must come back unchanged.',
    input: 'Honey never spoils because it is very low in water.',
    target: 'Honey never spoils because it is very low in water.',
  },
}
