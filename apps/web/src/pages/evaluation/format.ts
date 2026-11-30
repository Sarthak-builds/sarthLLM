import type { SftScores } from '@/data/types'

export function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined
}

export function fmt(v: unknown, digits = 3): string {
  const n = num(v)
  return n === undefined ? '—' : n.toFixed(digits)
}

export const SFT_METRICS = [
  { key: 'cer', label: 'CER', better: 'lower', help: 'Character error rate: edit distance to the target divided by target length.' },
  { key: 'exact_match', label: 'Exact match', better: 'higher', help: 'Share of outputs identical to the target text.' },
  { key: 'number_preservation', label: 'Number preservation', better: 'higher', help: 'Share of outputs that keep every number from the input unchanged.' },
  { key: 'failure_rate', label: 'Failure rate', better: 'lower', help: 'Share of outputs that are unusable (empty, runaway, or far from the input).' },
  { key: 'over_edit_rate', label: 'Over-edit rate', better: 'lower', help: 'Share of outputs that change text that should have been left alone.' },
] as const satisfies readonly { key: keyof SftScores; label: string; better: string; help: string }[]

export function asScores(v: unknown): Partial<SftScores> | undefined {
  return v && typeof v === 'object' ? (v as Partial<SftScores>) : undefined
}
