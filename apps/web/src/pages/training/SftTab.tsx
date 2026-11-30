import { useProject } from '@/data/useProject'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow,
} from '@/components/ui/table'
import { MetricChart } from './MetricChart'
import { ConfigTable } from './PretrainingTab'
import { formatLr } from './transforms'

export function SftTab() {
  const { sft } = useProject()
  const runs = sft.runs
  const train = (sft.config.train ?? {}) as Record<string, unknown>
  const hasChart = runs.length >= 2

  return (
    <div className="space-y-6">
      <div role="status" className="rounded-lg border border-dashed bg-muted/40 p-4 text-sm">
        <Badge variant="secondary" className="mb-2">Pending</Badge>
        <p className="font-medium">Only a {runs.length}-step smoke run exists so far.</p>
        <p className="mt-1 text-muted-foreground">
          It proves the pipeline works end to end (data, loss mask, trainer, metrics) and is not a quality result.
          The full Kaggle SFT run is still pending, so no instruction-tuning claims are made here.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>SFT runs</CardTitle>
          <CardDescription>Logged points from the smoke run.</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableCaption className="sr-only">SFT training steps and losses</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead scope="col">Step</TableHead>
                <TableHead scope="col" className="text-right">Train loss</TableHead>
                <TableHead scope="col" className="text-right">Val loss</TableHead>
                <TableHead scope="col" className="text-right">LR</TableHead>
                <TableHead scope="col" className="text-right">Grad norm</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {runs.map((r) => (
                <TableRow key={r.step}>
                  <TableCell className="tabular-nums">{r.step}</TableCell>
                  <TableCell className="text-right tabular-nums">{r.train_loss.toFixed(3)}</TableCell>
                  <TableCell className="text-right tabular-nums">{r.val_loss?.toFixed(3) ?? '–'}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatLr(r.lr)}</TableCell>
                  <TableCell className="text-right tabular-nums">{r.grad_norm.toFixed(2)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      {hasChart && (
        <MetricChart
          testId="chart-sft"
          title="SFT loss (smoke run)"
          description={`Only ${runs.length} points, so this shows plumbing, not a trend.`}
          data={runs.map((r) => ({ step: r.step, train: r.train_loss, val: r.val_loss }))}
          series={[
            { key: 'train', label: 'Train loss', color: 'var(--foreground)', dots: true },
            { key: 'val', label: 'Val loss', color: 'var(--chart-2)', dots: true },
          ]}
          yLabel="Loss"
          yFormat={(v) => v.toFixed(2)}
          summary={`SFT smoke run: train loss ${runs[0].train_loss.toFixed(2)} to ${runs[runs.length - 1].train_loss.toFixed(2)} over ${runs.length} steps.`}
        />
      )}

      <Card>
        <CardHeader>
          <CardTitle>SFT configuration</CardTitle>
          <CardDescription>
            Peak LR {formatLr(Number(train.lr))} cosine to {formatLr(Number(train.min_lr))}, batch {String(train.batch_size)}, {String(train.epochs)} epoch.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ConfigTable config={train} />
        </CardContent>
      </Card>
    </div>
  )
}
