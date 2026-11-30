import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from 'recharts'
import {
  type ChartConfig,
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
} from '@/components/ui/chart'
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

export interface Series {
  key: string
  label: string
  color: string
  dots?: boolean
  dashed?: boolean
}
export interface Annotation {
  x?: number
  y?: number
  label: string
}

interface Props {
  title: string
  description: string
  data: Record<string, number | undefined>[]
  xKey?: string
  xLabel?: string
  series: Series[]
  yLabel: string
  yDomain?: [number | string, number | string]
  yScale?: 'linear' | 'log'
  yFormat?: (v: number) => string
  xFormat?: (v: number) => string
  annotations?: Annotation[]
  summary: string
  testId: string
  actions?: React.ReactNode
}

/** One chart card: visible title, text summary for assistive tech, and a recharts line chart. */
export function MetricChart({
  title, description, data, xKey = 'step', xLabel = 'Optimizer step', series, yLabel, yDomain,
  yScale = 'linear', yFormat = (v) => String(v), xFormat = (v) => String(v),
  annotations = [], summary, testId, actions,
}: Props) {
  const config = Object.fromEntries(
    series.map((s) => [s.key, { label: s.label, color: s.color }]),
  ) as ChartConfig
  return (
    <Card data-testid={testId}>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
        {actions && <CardAction>{actions}</CardAction>}
      </CardHeader>
      <CardContent>
        <p className="sr-only">{summary}</p>
        <ChartContainer config={config} className="aspect-auto h-64 w-full" role="img" aria-label={summary}>
          <LineChart data={data} margin={{ left: 4, right: 12, top: 12, bottom: 12 }}>
            <CartesianGrid vertical={false} />
            <XAxis
              dataKey={xKey} type="number" domain={['dataMin', 'dataMax']}
              tickFormatter={xFormat} tickLine={false} axisLine={false} tickMargin={8}
              label={{ value: xLabel, position: 'insideBottom', offset: -6, fontSize: 11 }}
              height={52}
            />
            <YAxis
              scale={yScale} domain={yDomain ?? ['auto', 'auto']} allowDataOverflow
              tickFormatter={yFormat} tickLine={false} axisLine={false} width={64}
              label={{ value: yLabel, angle: -90, position: 'insideLeft', offset: 0, fontSize: 11 }}
            />
            <ChartTooltip
              cursor={{ strokeDasharray: '3 3' }}
              content={
                <ChartTooltipContent
                  labelFormatter={(_, p) => `${xLabel} ${p?.[0]?.payload?.[xKey] ?? ''}`}
                />
              }
            />
            {annotations.map((a) => (
              <ReferenceLine
                key={a.label} x={a.x} y={a.y} stroke="var(--muted-foreground)" strokeDasharray="4 4"
                label={{ value: a.label, position: 'insideTopRight', fontSize: 11, fill: 'var(--muted-foreground)' }}
              />
            ))}
            {series.map((s) => (
              <Line
                key={s.key} dataKey={s.key} name={s.label} type="monotone" stroke={s.color}
                strokeWidth={s.dots ? 0 : 2} strokeDasharray={s.dashed ? '5 4' : undefined}
                dot={s.dots ? { r: 4, fill: s.color, stroke: 'var(--background)', strokeWidth: 1 } : false}
                activeDot={{ r: 5 }} isAnimationActive={false} connectNulls
              />
            ))}
          </LineChart>
        </ChartContainer>
        <div className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
          {series.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2.5 rounded-full" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
