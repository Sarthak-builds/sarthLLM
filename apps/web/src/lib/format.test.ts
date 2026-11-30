import { fmtCompact, fmtFixed, fmtInt } from './format'

describe('format', () => {
  it('formats ints with separators', () => expect(fmtInt(1003832771)).toBe('1,003,832,771'))
  it('formats compact', () => expect(fmtCompact(124439808)).toBe('124.4M'))
  it('formats fixed', () => expect(fmtFixed(3.8912, 2)).toBe('3.89'))
})
