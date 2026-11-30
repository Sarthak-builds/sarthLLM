import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { fmt, formatShape, type Stage } from './stages'

export function StagePanel({ stage, t }: { stage: Stage; t: number }) {
  return (
    <Card id="stage-panel" className="lg:sticky lg:top-20 lg:self-start">
      <CardHeader>
        <CardTitle>
          <h2 className="text-lg font-semibold" aria-live="polite">{stage.label}</h2>
        </CardTitle>
        <CardDescription>{stage.short}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4 text-sm">
        <section aria-labelledby="sp-does">
          <h3 id="sp-does" className="font-medium">What it does</h3>
          <p className="text-muted-foreground">{stage.does}</p>
        </section>
        {stage.steps && (
          <section aria-labelledby="sp-steps">
            <h3 id="sp-steps" className="font-medium">Steps inside</h3>
            <ol className="list-decimal pl-5 text-muted-foreground">
              {stage.steps.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ol>
          </section>
        )}
        <section aria-labelledby="sp-why">
          <h3 id="sp-why" className="font-medium">Why this design</h3>
          <p className="text-muted-foreground">{stage.why}</p>
        </section>
        <section aria-labelledby="sp-shapes">
          <h3 id="sp-shapes" className="font-medium">Tensor shapes</h3>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1">
            <dt className="text-muted-foreground">In</dt>
            <dd>
              <code>{stage.input.sym}</code>{' '}
              <span className="text-muted-foreground">{stage.input.dtype}</span>
            </dd>
            <dt className="text-muted-foreground">Out</dt>
            <dd>
              <code>{stage.output.sym}</code>{' '}
              <span className="text-muted-foreground">{stage.output.dtype}</span>
            </dd>
            <dt className="text-muted-foreground">At T={t}</dt>
            <dd data-testid="panel-shape" className="break-words">
              <code>{formatShape(stage.input, t)} → {formatShape(stage.output, t)}</code>
            </dd>
          </dl>
        </section>
        <section aria-labelledby="sp-params">
          <h3 id="sp-params" className="font-medium">Parameters</h3>
          <p>
            {stage.params === null ? (
              <Badge variant="secondary">none</Badge>
            ) : (
              <Badge data-testid="panel-params">{fmt(stage.params)}</Badge>
            )}{' '}
            <span className="text-muted-foreground">{stage.paramNote}</span>
          </p>
        </section>
        <section aria-labelledby="sp-src">
          <h3 id="sp-src" className="font-medium">Source</h3>
          <code className="break-all text-xs">{stage.source}</code>
        </section>
      </CardContent>
    </Card>
  )
}
