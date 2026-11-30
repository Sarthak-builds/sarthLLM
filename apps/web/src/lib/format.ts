export const fmtInt = (n: number) => n.toLocaleString('en-US')
export const fmtCompact = (n: number) =>
  new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(n)
export const fmtFixed = (n: number, digits = 3) => n.toFixed(digits)
