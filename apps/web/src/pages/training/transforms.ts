import type { TrainMetric } from '@/data/types'

/** Exponential moving average; alpha in (0,1], higher = less smoothing. */
export function ema(values: number[], alpha = 0.3): number[] {
  const out: number[] = []
  let prev: number | undefined
  for (const v of values) {
    prev = prev === undefined ? v : alpha * v + (1 - alpha) * prev
    out.push(prev)
  }
  return out
}

/** Keep at most `max` evenly spaced points, always including first and last. */
export function downsample<T>(rows: T[], max: number): T[] {
  if (rows.length <= max || max < 2) return rows
  const out: T[] = []
  const stride = (rows.length - 1) / (max - 1)
  for (let i = 0; i < max; i++) out.push(rows[Math.round(i * stride)])
  return out
}

export function formatTokens(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`
  return String(n)
}

export function formatLr(lr: number): string {
  return lr.toExponential(1)
}

export interface Extremes {
  min: number
  max: number
  first: number
  last: number
}

export function extremes(rows: TrainMetric[], key: keyof TrainMetric): Extremes {
  const vals = rows.map((r) => Number(r[key])).filter((v) => Number.isFinite(v))
  return { min: Math.min(...vals), max: Math.max(...vals), first: vals[0], last: vals[vals.length - 1] }
}

/** Padded y-domain that does not start at zero. */
export function paddedDomain(values: number[], pad = 0.05): [number, number] {
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const span = hi - lo || Math.abs(hi) || 1
  return [lo - span * pad, hi + span * pad]
}
