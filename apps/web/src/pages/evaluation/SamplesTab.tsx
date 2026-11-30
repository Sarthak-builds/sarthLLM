import { useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'
import type { ProjectData } from '@/data/types'

export function SamplesTab({ samples }: { samples: ProjectData['samples'] | undefined }) {
  const list = Array.isArray(samples?.samples) ? samples.samples : []
  const [selected, setSelected] = useState(0)
  if (!samples || list.length === 0) {
    return <p className="rounded-lg border border-dashed p-6 text-sm text-muted-foreground">No generation samples have been recorded yet.</p>
  }
  const current = list[Math.min(selected, list.length - 1)]
  const outputs = [
    { label: 'Greedy', text: current.greedy, note: 'Deterministic: most likely token at every step' },
    { label: 'Sampled', text: current.sampled, note: `temperature ${samples.temperature}, top_k ${samples.top_k}, seed ${samples.seed}` },
  ]
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-2">
        <Badge variant="outline">temperature {samples.temperature}</Badge>
        <Badge variant="outline">top_k {samples.top_k}</Badge>
        <Badge variant="outline">seed {samples.seed}</Badge>
      </div>
      <div role="note" className="rounded-lg border bg-muted/50 p-4 text-sm text-muted-foreground">
        Greedy decoding always takes the most likely next token, so a small base model often falls into repetition loops. Sampling adds variety
        but drifts off-topic.
      </div>
      <div className="grid gap-4 lg:grid-cols-[16rem_1fr]">
        <ul aria-label="Prompts" className="flex flex-col gap-1">
          {list.map((s, i) => (
            <li key={`${i}-${s.prompt}`}>
              <button
                type="button"
                aria-pressed={i === selected}
                onClick={() => setSelected(i)}
                className={cn(
                  'w-full rounded-md border px-3 py-2 text-left text-sm transition-colors hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring',
                  i === selected && 'border-primary bg-muted font-medium',
                )}
              >
                {s.prompt}
              </button>
            </li>
          ))}
        </ul>
        <div className="grid gap-4 md:grid-cols-2">
          {outputs.map((o) => (
            <Card key={o.label}>
              <CardHeader>
                <CardTitle>{o.label}</CardTitle>
                <CardDescription>{o.note}</CardDescription>
              </CardHeader>
              <CardContent>
                <pre className="whitespace-pre-wrap break-words font-mono text-sm">{o.text || '(empty)'}</pre>
              </CardContent>
            </Card>
          ))}
        </div>
      </div>
    </div>
  )
}
