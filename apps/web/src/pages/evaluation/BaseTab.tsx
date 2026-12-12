import { Bar, BarChart, CartesianGrid, ReferenceLine, XAxis, YAxis } from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from '@/components/ui/chart'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { ProjectData } from '@/data/types'
import { fmt, num } from './format'

const CHANCE = 0.25
const config = { value: { label: 'Accuracy', color: 'var(--primary)' } } satisfies ChartConfig

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <Card size="sm">
      <CardHeader>
        <CardDescription>{label}</CardDescription>
        <CardTitle className="text-2xl tabular-nums">{value}</CardTitle>
      </CardHeader>
      {note && <CardContent className="text-xs text-muted-foreground">{note}</CardContent>}
    </Card>
  )
}

function Compare({ first, second }: { first: Record<string, unknown>; second: Record<string, unknown> }) {
  const rows = [
    { label: 'Test loss', key: 'test_loss', digits: 3, better: 'lower' },
    { label: 'Perplexity', key: 'perplexity', digits: 1, better: 'lower' },
    { label: 'HellaSwag acc', key: 'hellaswag_acc', digits: 3, better: 'higher' },
    { label: 'HellaSwag acc_norm', key: 'hellaswag_acc_norm', digits: 3, better: 'higher' },
  ]
  const se = num(second.hellaswag_stderr)
  return (
    <Card>
      <CardHeader>
        <CardTitle>Run 1 against run 2</CardTitle>
        <CardDescription>
          Same {String(second.test_windows)} held-out windows and {String(second.hellaswag_examples)} HellaSwag examples for both.
          Run 2 continued pretraining on 500M further tokens (about 995M in total).
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Metric</TableHead>
              <TableHead className="text-right">Run 1</TableHead>
              <TableHead className="text-right">Run 2</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={r.key}>
                <TableCell>
                  {r.label} <span className="text-xs text-muted-foreground">({r.better} is better)</span>
                </TableCell>
                <TableCell className="text-right tabular-nums">{fmt(first[r.key], r.digits)}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(second[r.key], r.digits)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <p className="text-sm text-muted-foreground">
          Loss and perplexity improved clearly. The HellaSwag changes are inside the noise
          {se !== undefined ? ` (standard error ±${fmt(se)})` : ''}, so there is no measurable gain on that benchmark yet.
        </p>
      </CardContent>
    </Card>
  )
}

export function BaseTab({ evaluation }: { evaluation: ProjectData['evaluation'] | undefined }) {
  const continued = evaluation?.base_continued
  const hasContinued = !!continued && Object.keys(continued).length > 0
  const base = hasContinued ? continued : evaluation?.base
  if (!base || Object.keys(base).length === 0) {
    return <p className="rounded-lg border border-dashed p-6 text-sm text-muted-foreground">No base-model evaluation has been recorded yet.</p>
  }
  const acc = num(base.hellaswag_acc)
  const accNorm = num(base.hellaswag_acc_norm)
  const se = num(base.hellaswag_stderr)
  const examples = num(base.hellaswag_examples)
  const testWindows = num(base.test_windows)
  const seNote = se === undefined ? undefined : `± ${fmt(se)} standard error (HellaSwag)`
  const data = [
    { name: 'acc', value: acc },
    { name: 'acc_norm', value: accNorm },
  ].filter((d) => d.value !== undefined)
  const standard = Array.isArray(evaluation?.standard)
    ? evaluation.standard.filter((s): s is string => typeof s === 'string')
    : []
  const best = Math.max(acc ?? 0, accNorm ?? 0)

  return (
    <div className="space-y-6">
      <div role="note" className="rounded-lg border bg-muted/50 p-4 text-sm">
        <p className="font-medium">Subset evaluation</p>
        <p className="mt-1 text-muted-foreground">
          {examples ? `HellaSwag used ${examples} examples. ` : ''}
          {typeof base.device === 'string' ? `Run on ${base.device}. ` : ''}
          Loss is per-token cross-entropy and acc_norm is length-normalised. {evaluation?.caveat ?? ''}
        </p>
      </div>
      {hasContinued && evaluation?.base && <Compare first={evaluation.base} second={continued} />}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Test loss" value={fmt(base.test_loss)} note={testWindows ? `${testWindows} held-out windows` : undefined} />
        <Stat label="Perplexity" value={fmt(base.perplexity, 1)} note="exp(test loss)" />
        <Stat label="HellaSwag acc" value={fmt(acc)} note={seNote} />
        <Stat label="HellaSwag acc_norm" value={fmt(accNorm)} note={seNote} />
      </div>
      {data.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>HellaSwag against random guessing</CardTitle>
            <CardDescription>
              Dashed line: random guess among 4 endings ({CHANCE}). Bars: this model&apos;s accuracy and length-normalised accuracy
              {se !== undefined ? `, standard error ±${fmt(se)}` : ''}.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              config={config}
              className="h-56 w-full"
              role="img"
              aria-label={`HellaSwag accuracy ${fmt(acc)} and normalised accuracy ${fmt(accNorm)}, compared with random guessing at ${CHANCE}.`}
            >
              <BarChart data={data} margin={{ top: 16, right: 16 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="name" tickLine={false} axisLine={false} />
                <YAxis domain={[0, Math.max(0.5, Math.ceil(best * 20) / 20)]} tickLine={false} axisLine={false} width={40} />
                <ChartTooltip content={<ChartTooltipContent hideLabel />} />
                <ReferenceLine
                  y={CHANCE}
                  stroke="var(--muted-foreground)"
                  strokeDasharray="4 4"
                  label={{ value: `chance ${CHANCE}`, position: 'insideTopRight', fill: 'var(--muted-foreground)', fontSize: 12 }}
                />
                <Bar dataKey="value" fill="var(--color-value)" radius={4} isAnimationActive={false} />
              </BarChart>
            </ChartContainer>
            {se !== undefined && se > 0 && (
              <p className="mt-3 text-sm text-muted-foreground">
                The better of the two scores is {fmt(Math.abs(best - CHANCE) / se, 1)} standard errors {best >= CHANCE ? 'above' : 'below'} chance on this subset.
              </p>
            )}
          </CardContent>
        </Card>
      )}
      {standard.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>How each number is measured</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
              {standard.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
