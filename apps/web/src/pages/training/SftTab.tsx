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
  const summary = sft.run
  const previous = sft.previous?.run
  const isFull = !!summary?.is_full
  // validation loss that climbs well past its best means the run overfit: best.pt, not the last step, is the model
  const overfit =
    summary?.best_val_loss != null && summary.final_val_loss != null && summary.final_val_loss > summary.best_val_loss * 1.05
  // a full run has over a thousand log lines: the table shows evenly spaced points, plus the first, best and last
  const shown = isFull
    ? runs.filter((r, i) => i === 0 || i === runs.length - 1 || r.step === summary?.best_step || r.step % 1000 === 0)
    : runs

  return (
    <div className="space-y-6">
      {isFull && summary ? (
        <div role="status" className="rounded-lg border bg-muted/40 p-4 text-sm">
          <Badge variant="secondary" className="mb-2">Completed on Kaggle</Badge>
          <p className="font-medium">
            {summary.steps.toLocaleString()} steps, {summary.examples_seen?.toLocaleString()} examples, one epoch.
          </p>
          <p className="mt-1 text-muted-foreground">
            Validation loss fell from {summary.first_val_loss?.toFixed(2)} to {summary.final_val_loss?.toFixed(2)}.
            The best checkpoint is step {summary.best_step} (val loss {summary.best_val_loss?.toFixed(3)}).{' '}
            {overfit
              ? `After that validation loss climbed back to ${summary.final_val_loss?.toFixed(3)}: the model started to overfit, so the best checkpoint is used, not the last step, and a rerun could stop near step ${Math.ceil(((summary.best_step ?? 0) * 1.5) / 100) * 100}.`
              : 'The loss then stayed flat, so the task format was learned early.'}{' '}
            Validation loss measures response tokens only, so check the Evaluation page for whether the model actually beats copying
            the input.
          </p>
          {previous && (
            <p className="mt-2 text-muted-foreground">
              This run is fine-tuned from the run-2 base. Fine-tuned from the run-1 base, the best validation loss was{' '}
              {previous.best_val_loss?.toFixed(3)} (step {previous.best_step}), so the better base lowered it by{' '}
              {((previous.best_val_loss ?? 0) - (summary.best_val_loss ?? 0)).toFixed(3)}.
            </p>
          )}
        </div>
      ) : (
        <div role="status" className="rounded-lg border border-dashed bg-muted/40 p-4 text-sm">
          <Badge variant="secondary" className="mb-2">Pending</Badge>
          <p className="font-medium">Only a {runs.length}-step smoke run exists so far.</p>
          <p className="mt-1 text-muted-foreground">
            It proves the pipeline works end to end (data, loss mask, trainer, metrics) and is not a quality result.
            The full Kaggle SFT run is still pending, so no instruction-tuning claims are made here.
          </p>
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle>SFT runs</CardTitle>
          <CardDescription>{isFull ? 'Evenly spaced points from the full run, plus the first, best and last.' : 'Logged points from the smoke run.'}</CardDescription>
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
              {shown.map((r) => (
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
          title={isFull ? 'SFT loss' : 'SFT loss (smoke run)'}
          description={isFull ? 'Training loss is logged every 10 steps and validation loss every 50.' : `Only ${runs.length} points, so this shows plumbing, not a trend.`}
          data={runs.map((r) => ({ step: r.step, train: r.train_loss, val: r.val_loss }))}
          series={[
            { key: 'train', label: 'Train loss', color: 'var(--chart-1)', dots: !isFull },
            { key: 'val', label: 'Val loss', color: 'var(--chart-2)', dots: !isFull },
          ]}
          yLabel="Loss"
          yFormat={(v) => v.toFixed(2)}
          summary={`SFT ${isFull ? 'run' : 'smoke run'}: train loss ${runs[0].train_loss.toFixed(2)} to ${runs[runs.length - 1].train_loss.toFixed(2)} over ${runs.length} steps.`}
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
