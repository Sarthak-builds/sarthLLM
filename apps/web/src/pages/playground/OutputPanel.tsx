import { useEffect, useRef, useState } from 'react'
import { CheckIcon, CopyIcon } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import type { GenerateResult } from './api'

interface OutputPanelProps {
  result: GenerateResult | null
  loading: boolean
  error: string | null
}

export function OutputPanel({ result, loading, error }: OutputPanelProps) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])

  async function copy() {
    if (!result) return
    try {
      await navigator.clipboard.writeText(result.completion)
      setCopied(true)
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(() => setCopied(false), 1500)
    } catch {
      // clipboard unavailable (insecure context or denied); the text stays selectable
    }
  }

  return (
    <div className="grid gap-3">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-medium">Output</h2>
        <Button variant="outline" size="sm" onClick={copy} disabled={!result?.completion}>
          {copied ? <CheckIcon data-icon="inline-start" /> : <CopyIcon data-icon="inline-start" />}
          {copied ? 'Copied' : 'Copy'}
        </Button>
      </div>
      <div
        aria-live="polite"
        aria-busy={loading}
        className="min-h-32 rounded-lg border bg-muted/40 p-3 text-sm"
      >
        {loading ? (
          <div className="grid gap-2" role="status" aria-label="Generating">
            <Skeleton className="h-4 w-full" />
            <Skeleton className="h-4 w-4/5" />
          </div>
        ) : error ? (
          <p className="text-destructive">{error}</p>
        ) : result ? (
          <p className="whitespace-pre-wrap break-words">
            {result.completion || <span className="text-muted-foreground">(empty completion)</span>}
          </p>
        ) : (
          <p className="text-muted-foreground">The generated text appears here.</p>
        )}
      </div>
      {result?.guarded && !loading && !error && (
        <p className="text-sm text-muted-foreground">
          The editor's draft was unreliable, so your input is returned unchanged.
        </p>
      )}
      {result && !loading && !error && (
        <ul className="flex flex-wrap gap-2" aria-label="Generation stats">
          <li>
            <Badge variant="secondary">
              {result.tokens_per_sec ? `${result.tokens_per_sec.toFixed(1)} tok/s` : 'n/a tok/s'}
            </Badge>
          </li>
          <li>
            <Badge variant="secondary">{result.new_tokens} tokens</Badge>
          </li>
          <li>
            <Badge variant="secondary">{result.seconds.toFixed(2)} s</Badge>
          </li>
          <li>
            <Badge variant="secondary">{result.device}</Badge>
          </li>
          {result.step != null && (
            <li>
              <Badge variant="secondary">step {result.step}</Badge>
            </li>
          )}
        </ul>
      )}
    </div>
  )
}
