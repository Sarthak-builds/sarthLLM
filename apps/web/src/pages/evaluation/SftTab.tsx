import { Bar, BarChart, CartesianGrid, Legend, XAxis, YAxis } from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from '@/components/ui/chart'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import type { ProjectData } from '@/data/types'
import { asScores, fmt, num, SFT_METRICS } from './format'

const config = {
  model: { label: 'SFT model', color: 'var(--primary)' },
  copy: { label: 'Copy input', color: 'var(--chart-2)' },
  rule: { label: 'Rule baseline', color: 'var(--chart-1)' },
} satisfies ChartConfig

export function SftTab({ evaluation }: { evaluation: ProjectData['evaluation'] | undefined }) {
  const final = evaluation?.sft_final
  const hasFinal = !!final && Object.keys(final).length > 0
  const smoke = hasFinal ? final : evaluation?.sft_smoke
  const model = asScores(smoke?.model)
  const copy = asScores(smoke?.baseline_copy)
  const rule = asScores(smoke?.baseline_rule)
  if (!model && !copy && !rule) {
    return <p className="rounded-lg border border-dashed p-6 text-sm text-muted-foreground">No SFT evaluation has been recorded yet.</p>
  }
  const n = num(smoke?.n) ?? model?.n
  const rows = SFT_METRICS.map((m) => ({
    ...m,
    model: num(model?.[m.key]),
    copy: num(copy?.[m.key]),
    rule: num(rule?.[m.key]),
  }))
  const chartData = rows.map((r) => ({ metric: r.label, model: r.model, copy: r.copy, rule: r.rule }))
  const byTask =
    smoke?.by_task && typeof smoke.by_task === 'object' ? Object.entries(smoke.by_task as Record<string, unknown>) : []
  const verdict =
    model?.cer !== undefined && copy?.cer !== undefined
      ? model.cer > copy.cer
        ? `The ${hasFinal ? 'SFT model' : 'smoke model'} currently scores worse than simply copying the input (higher CER).`
        : `The ${hasFinal ? 'SFT model' : 'smoke model'} scores at least as well as copying the input on CER.`
      : ''
  const summary = rows.map((r) => `${r.label}: model ${fmt(r.model)}, copy ${fmt(r.copy)}, rule ${fmt(r.rule)}`).join('; ')

  return (
    <div className="space-y-6">
      <div role="note" className="rounded-lg border bg-muted/50 p-4 text-sm">
        <p className="font-medium">{hasFinal ? 'Small-sample evaluation' : 'Smoke evaluation only'}{n ? ` (n=${n})` : ''}</p>
        <p className="mt-1 text-muted-foreground">
          {hasFinal
            ? `Scores the trained Kaggle SFT checkpoint on ${n ?? 'a few'} held-out test examples. The sample is small, so treat differences as indicative, not precise. `
            : `This is a pipeline check on ${n ?? 'a few'} examples, not a full evaluation. `}
          {verdict}{hasFinal ? '' : ' The full evaluation after the Kaggle SFT run is pending.'}
        </p>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Model vs baselines</CardTitle>
          <CardDescription>
            Lower is better for CER, failure rate and over-edit rate; higher is better for exact match and number preservation.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <ChartContainer
            config={config}
            className="h-96 w-full"
            role="img"
            aria-label={`Grouped bars comparing the SFT model, copy-input and rule baselines. ${summary}`}
          >
            <BarChart data={chartData} layout="vertical" margin={{ top: 8, right: 16 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" domain={[0, 'auto']} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="metric" tickLine={false} axisLine={false} width={140} tick={{ fontSize: 12 }} />
              <ChartTooltip content={<ChartTooltipContent />} />
              <Legend />
              <Bar dataKey="model" fill="var(--color-model)" radius={3} isAnimationActive={false} />
              <Bar dataKey="copy" fill="var(--color-copy)" radius={3} isAnimationActive={false} />
              <Bar dataKey="rule" fill="var(--color-rule)" stroke="var(--border)" radius={3} isAnimationActive={false} />
            </BarChart>
          </ChartContainer>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Metric</TableHead>
                <TableHead className="text-right">SFT model</TableHead>
                <TableHead className="text-right">Copy input</TableHead>
                <TableHead className="text-right">Rule baseline</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((r) => (
                <TableRow key={r.key}>
                  <TableCell>
                    {r.label} <span className="text-xs text-muted-foreground">({r.better} is better)</span>
                  </TableCell>
                  <TableCell className="text-right tabular-nums">{fmt(r.model)}</TableCell>
                  <TableCell className="text-right tabular-nums">{fmt(r.copy)}</TableCell>
                  <TableCell className="text-right tabular-nums">{fmt(r.rule)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
      {byTask.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>By task</CardTitle>
            <CardDescription>One example per task, so each row is a single data point.</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Task</TableHead>
                  <TableHead className="text-right">n</TableHead>
                  <TableHead className="text-right">CER</TableHead>
                  <TableHead className="text-right">Exact</TableHead>
                  <TableHead className="text-right">Numbers kept</TableHead>
                  <TableHead className="text-right">Failure</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {byTask.map(([task, v]) => {
                  const s = asScores(v)
                  return (
                    <TableRow key={task}>
                      <TableCell className="capitalize">{task}</TableCell>
                      <TableCell className="text-right tabular-nums">{s?.n ?? '—'}</TableCell>
                      <TableCell className="text-right tabular-nums">{fmt(s?.cer)}</TableCell>
                      <TableCell className="text-right tabular-nums">{fmt(s?.exact_match)}</TableCell>
                      <TableCell className="text-right tabular-nums">{fmt(s?.number_preservation)}</TableCell>
                      <TableCell className="text-right tabular-nums">{fmt(s?.failure_rate)}</TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}
      <Card>
        <CardContent>
          <details>
            <summary className="cursor-pointer text-sm font-medium focus-visible:outline-2 focus-visible:outline-ring">
              Metric definitions
            </summary>
            <dl className="mt-3 space-y-2 text-sm">
              {SFT_METRICS.map((m) => (
                <div key={m.key}>
                  <dt className="font-medium">{m.label}</dt>
                  <dd className="text-muted-foreground">{m.help}</dd>
                </div>
              ))}
            </dl>
          </details>
        </CardContent>
      </Card>
    </div>
  )
}
