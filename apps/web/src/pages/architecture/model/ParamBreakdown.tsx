import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from 'recharts'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from '@/components/ui/chart'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { fmt, type ModelConfig, type ParamCounts } from './stages'

const chartConfig = { value: { label: 'Parameters', color: 'var(--chart-1)' } } satisfies ChartConfig

export function ParamBreakdown({
  c,
  p,
  reported,
}: {
  c: ModelConfig
  p: ParamCounts
  reported: number
}) {
  const rows = [
    { short: 'Token emb', part: 'Token embedding (also output head)', value: p.tokenEmbedding },
    { short: 'Position emb', part: 'Position embedding', value: p.positionEmbedding },
    { short: 'Attention', part: `Attention ×${c.layers}`, value: p.attention * c.layers },
    { short: 'Feed-forward', part: `Feed-forward ×${c.layers}`, value: p.feedForward * c.layers },
    { short: 'LayerNorms', part: `LayerNorms (${2 * c.layers} + final)`, value: p.layerNorm * 2 * c.layers + p.finalNorm },
  ]
  const sum = rows.reduce((a, r) => a + r.value, 0)
  const matches = sum === p.total && p.total === reported
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          <h2 className="text-lg font-semibold">Parameter breakdown</h2>
        </CardTitle>
        <CardDescription>
          Computed from the config, then cross-checked against the generated project data.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="font-medium tabular-nums" data-testid="param-total">{fmt(p.total)}</span>
          <span className="text-muted-foreground">parameters</span>
          <Badge variant={matches ? 'secondary' : 'destructive'} data-testid="param-check">
            {matches ? 'matches project.json' : `mismatch: project.json has ${fmt(reported)}`}
          </Badge>
        </div>
        <ChartContainer
          config={chartConfig}
          className="aspect-auto h-64 w-full"
          role="img"
          aria-label="Bar chart of parameters per component, in millions"
        >
          <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 16 }}>
            <CartesianGrid horizontal={false} />
            <YAxis dataKey="short" type="category" width={84} tickLine={false} axisLine={false} />
            <XAxis type="number" tickFormatter={(v: number) => `${(v / 1e6).toFixed(0)}M`} />
            <ChartTooltip content={<ChartTooltipContent hideLabel nameKey="short" />} />
            <Bar dataKey="value" fill="var(--color-value)" radius={4} isAnimationActive={false} />
          </BarChart>
        </ChartContainer>
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Component</TableHead>
                <TableHead className="text-right">Parameters</TableHead>
                <TableHead className="text-right">Share</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((r) => (
                <TableRow key={r.part}>
                  <TableCell className="whitespace-normal">{r.part}</TableCell>
                  <TableCell className="text-right tabular-nums">{fmt(r.value)}</TableCell>
                  <TableCell className="text-right tabular-nums">{((r.value / p.total) * 100).toFixed(1)}%</TableCell>
                </TableRow>
              ))}
              <TableRow>
                <TableCell className="font-medium">Total</TableCell>
                <TableCell className="text-right font-medium tabular-nums">{fmt(p.total)}</TableCell>
                <TableCell className="text-right tabular-nums">100%</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
        <p className="text-sm text-muted-foreground">
          <strong className="text-foreground">Weight tying:</strong> the output head reuses the token embedding matrix,
          so it adds no parameters. Untied, the model would carry another {fmt(p.untiedExtra)} (about{' '}
          {((p.untiedExtra / p.total) * 100).toFixed(0)}% more).
        </p>
      </CardContent>
    </Card>
  )
}
