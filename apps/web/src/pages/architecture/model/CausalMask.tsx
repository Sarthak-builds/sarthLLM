import { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'

const TOKENS = ['The', 'cat', 'sat', 'on', 'the', 'mat', 'and', 'slept']

export function CausalMask() {
  const [row, setRow] = useState(3)
  const seen = TOKENS.slice(0, row + 1)
  const hidden = TOKENS.slice(row + 1)
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          <h2 className="text-lg font-semibold">Attention intuition: the causal mask</h2>
        </CardTitle>
        <CardDescription>
          Each row is a query token; filled cells are the tokens it may attend to. Hover or focus a row.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div className="overflow-x-auto">
          <table className="border-separate border-spacing-1 text-xs" aria-label="Causal attention mask, 8 by 8">
            <thead>
              <tr>
                <th scope="col" className="sr-only">Query token</th>
                {TOKENS.map((tok, c) => (
                  <th key={c} scope="col" className="px-1 font-normal text-muted-foreground">
                    {tok}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {TOKENS.map((tok, r) => (
                <tr key={r}>
                  <th scope="row" className="pr-2 text-right font-normal">
                    <button
                      type="button"
                      aria-pressed={row === r}
                      data-testid={`mask-row-${r}`}
                      onMouseEnter={() => setRow(r)}
                      onFocus={() => setRow(r)}
                      onClick={() => setRow(r)}
                      className={cn(
                        'rounded px-1.5 py-0.5 outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
                        row === r ? 'bg-primary text-primary-foreground' : 'hover:bg-muted',
                      )}
                    >
                      {tok}
                    </button>
                  </th>
                  {TOKENS.map((_, c) => {
                    const visible = c <= r
                    return (
                      <td
                        key={c}
                        data-visible={visible}
                        className={cn(
                          'size-6 rounded-sm border',
                          visible ? (row === r ? 'bg-primary' : 'bg-primary/30') : 'bg-muted',
                        )}
                      >
                        <span className="sr-only">{visible ? 'visible' : 'masked'}</span>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-sm text-muted-foreground" aria-live="polite" data-testid="mask-caption">
          {'"'}{TOKENS[row]}{'"'} can see: {seen.join(', ')}.{' '}
          {hidden.length > 0
            ? `It cannot see the future tokens: ${hidden.join(', ')}.`
            : 'It is the last token, so nothing is hidden from it.'}
        </p>
      </CardContent>
    </Card>
  )
}
