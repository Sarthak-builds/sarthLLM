import { ChevronLeft, ChevronRight } from 'lucide-react'
import type { ReactNode } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import { STATUS_LABEL, type LaneDef, type WorkflowStep } from './types'

interface Props {
  step: WorkflowStep
  index: number
  total: number
  lane?: LaneDef
  onPrev: () => void
  onNext: () => void
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-1">
      <h3 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">{title}</h3>
      {children}
    </section>
  )
}

export function ExplanationPanel({ step, index, total, lane, onPrev, onNext }: Props) {
  const e = step.explanation
  return (
    <Card className="gap-4" data-testid="explanation-panel">
      <CardHeader className="gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <span className="font-mono">
            Step {index + 1} of {total}
          </span>
          {lane && <Badge variant="outline">{lane.label}</Badge>}
          <Badge variant={step.status === 'done' ? 'secondary' : 'outline'}>{STATUS_LABEL[step.status]}</Badge>
        </div>
        <CardTitle className="text-xl" id="step-title">
          <h2>{step.title}</h2>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        <div className="space-y-4" aria-live="polite">
          <Section title="What we did">
            <p>{e.what}</p>
          </Section>
          <Section title="Why">
            <p>{e.why}</p>
          </Section>
          {e.numbers.length > 0 && (
            <Section title="Key numbers">
              <dl>
                {e.numbers.map((n) => (
                  <div key={n.label} className="flex justify-between gap-4 border-b py-1 last:border-0">
                    <dt className="text-muted-foreground">{n.label}</dt>
                    <dd className="text-right font-mono tabular-nums">{n.value}</dd>
                  </div>
                ))}
              </dl>
            </Section>
          )}
          <Section title="Trade-off">
            <p>{e.tradeoff}</p>
          </Section>
        </div>
        <Separator />
        <Section title="Source files">
          <ul className="space-y-1">
            {e.files.map((f) => (
              <li key={f}>
                <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs break-all">{f}</code>
              </li>
            ))}
          </ul>
        </Section>
        {e.configKeys.length > 0 && (
          <Section title="Config keys">
            <ul className="flex flex-wrap gap-1.5">
              {e.configKeys.map((k) => (
                <li key={k}>
                  <code className="rounded border px-1.5 py-0.5 font-mono text-xs">{k}</code>
                </li>
              ))}
            </ul>
          </Section>
        )}
        <div className="flex items-center justify-between gap-2 pt-2">
          <Button variant="outline" size="sm" onClick={onPrev} disabled={index === 0}>
            <ChevronLeft aria-hidden /> Previous
          </Button>
          <Button size="sm" onClick={onNext} disabled={index === total - 1}>
            Next <ChevronRight aria-hidden />
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
