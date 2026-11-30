import { describe, expect, it } from 'vitest'
import { downsample, ema, extremes, formatTokens, paddedDomain } from './transforms'

describe('transforms', () => {
  it('ema keeps length and first value, smooths a spike', () => {
    const out = ema([1, 1, 10, 1], 0.3)
    expect(out).toHaveLength(4)
    expect(out[0]).toBe(1)
    expect(out[2]).toBeLessThan(10)
  })
  it('downsample keeps endpoints and caps length', () => {
    const rows = Array.from({ length: 189 }, (_, i) => i)
    const out = downsample(rows, 50)
    expect(out).toHaveLength(50)
    expect(out[0]).toBe(0)
    expect(out[49]).toBe(188)
    expect(downsample([1, 2, 3], 50)).toEqual([1, 2, 3])
  })
  it('formats tokens', () => {
    expect(formatTokens(494927872)).toBe('494.9M')
    expect(formatTokens(2_500_000_000)).toBe('2.50B')
  })
  it('extremes and domain', () => {
    const e = extremes([{ train_loss: 9 }, { train_loss: 4 }] as never, 'train_loss')
    expect(e).toEqual({ min: 4, max: 9, first: 9, last: 4 })
    const [lo, hi] = paddedDomain([3, 4])
    expect(lo).toBeLessThan(3)
    expect(hi).toBeGreaterThan(4)
  })
})
