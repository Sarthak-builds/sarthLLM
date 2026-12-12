import { useMemo, useState } from 'react'
import { useProject } from '@/data/useProject'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow,
} from '@/components/ui/table'
import { MetricChart } from './MetricChart'
import { CONFIG_HINTS } from './configHints'
import { ema, extremes, formatLr, formatTokens, paddedDomain } from './transforms'

const FG = 'var(--chart-1)'
const MUTED = 'var(--chart-2)'

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <Card size="sm">
      <CardHeader>
        <CardDescription>{label}</CardDescription>
        <CardTitle className="text-2xl tabular-nums">{value}</CardTitle>
      </CardHeader>
      {hint && <CardContent className="text-xs text-muted-foreground">{hint}</CardContent>}
    </Card>
  )
}

export function PretrainingTab({ run = 'base' }: { run?: 'base' | 'continued' }) {
  const { training: first } = useProject()
  const continued = run === 'continued' && first.continued !== undefined
  const training = continued && first.continued ? first.continued : first
  const { metrics, eval_points: evalPoints, summary, config } = training
  const [logScale, setLogScale] = useState(false)
  const [showConfig, setShowConfig] = useState(false)

  const lossData = useMemo(() => {
    const byStep = new Map<number, { step: number; train?: number; test?: number }>()
    for (const m of metrics) byStep.set(m.step, { step: m.step, train: m.train_loss })
    for (const e of evalPoints) {
      const row = byStep.get(e.step) ?? { step: e.step }
      row.test = e.test_loss
      byStep.set(e.step, row)
    }
    return [...byStep.values()].sort((a, b) => a.step - b.step)
  }, [metrics, evalPoints])

  const gradData = useMemo(() => {
    const smooth = ema(metrics.map((m) => m.grad_norm), 0.3)
    return metrics.map((m, i) => ({ step: m.step, grad: m.grad_norm, smooth: smooth[i] }))
  }, [metrics])

  const loss = extremes(metrics, 'train_loss')
  const tput = extremes(metrics, 'tokens_per_sec')
  const mem = extremes(metrics, 'gpu_mem_gb')
  const grad = extremes(metrics, 'grad_norm')
  const lr = extremes(metrics, 'lr')
  const warmup = Number(config.warmup_steps)
  const peak = Number(config.peak_lr)
  const floor = Number(config.min_lr)
  const testLoss = Number(summary.test_loss)
  const lossDomain: [number, number] = logScale ? [3.5, 10] : paddedDomain([loss.min, loss.max], 0.04)
  const tokensTotal = Number(summary.tokens_total)
  const startLoss = Number(summary.start_test_loss)

  return (
    <div className="space-y-6">
      <section aria-labelledby="train-summary" className="space-y-3">
        <h2 id="train-summary" className="text-lg font-semibold">Run summary</h2>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat label="Steps" value={Number(summary.steps).toLocaleString()} hint={`${Number(summary.sessions)} Kaggle sessions`} />
          <Stat
            label="Tokens seen"
            value={formatTokens(Number(summary.tokens_seen))}
            hint={continued ? `${formatTokens(tokensTotal)} with run 1` : `${Number(summary.tokens_per_step).toLocaleString()} per step`}
          />
          <Stat label="Final train loss" value={Number(summary.train_loss).toFixed(3)} />
          <Stat
            label="Final test loss"
            value={testLoss.toFixed(3)}
            hint={continued ? `${startLoss.toFixed(3)} after run 1, same held-out text` : 'held-out windows'}
          />
          <Stat label="Perplexity" value={Math.exp(testLoss).toFixed(1)} hint="exp(test loss)" />
          <Stat label="Wall time" value={`${summary.hours} h`} />
          <Stat label="GPU" value="Tesla T4" hint={String(summary.precision)} />
          <Stat label="Throughput" value={`${Number(summary.tokens_per_sec).toLocaleString()} tok/s`} />
        </div>
      </section>

      <section aria-labelledby="train-charts" className="space-y-4">
        <h2 id="train-charts" className="text-lg font-semibold">Curves</h2>
        <MetricChart
          testId="chart-loss"
          title="Loss"
          description="Cross-entropy per token. Lower is better; the axis does not start at zero."
          data={lossData}
          series={[
            { key: 'train', label: 'Train loss', color: FG },
            { key: 'test', label: 'Test loss (every 250 steps)', color: MUTED, dots: true },
          ]}
          yLabel="Loss (nats/token)"
          yDomain={lossDomain}
          yScale={logScale ? 'log' : 'linear'}
          yFormat={(v) => v.toFixed(1)}
          summary={`Train loss falls from ${loss.first.toFixed(2)} at step 10 to ${loss.last.toFixed(2)} at step ${summary.steps}. Final test loss ${testLoss.toFixed(2)}.`}
          actions={
            continued ? undefined : (
              <Button size="sm" variant="outline" aria-pressed={logScale} onClick={() => setLogScale((v) => !v)}>
                {logScale ? 'Log scale' : 'Linear scale'}
              </Button>
            )
          }
        />
        <div className="grid gap-4 lg:grid-cols-2">
          <MetricChart
            testId="chart-lr"
            title="Learning rate schedule"
            description="Linear warmup, then cosine decay to a floor of 10% of peak."
            data={metrics.map((m) => ({ step: m.step, lr: m.lr }))}
            series={[{ key: 'lr', label: 'Learning rate', color: FG }]}
            yLabel="Learning rate"
            yFormat={formatLr}
            annotations={[
              { x: warmup, label: `Warmup ends` },
              { y: floor, label: `Floor ${formatLr(floor)}` },
            ]}
            summary={`Learning rate rises to ${formatLr(peak)} by step ${warmup}, then decays to ${formatLr(lr.last)}.`}
          />
          <MetricChart
            testId="chart-grad"
            title="Gradient norm"
            description="Size of the gradient before clipping (clip at 1.0). Smoothed line is an EMA, alpha 0.3."
            data={gradData}
            series={[
              { key: 'grad', label: 'Raw', color: MUTED },
              { key: 'smooth', label: 'Smoothed (EMA)', color: FG },
            ]}
            yLabel="Grad norm"
            yFormat={(v) => v.toFixed(1)}
            summary={`Gradient norm starts near ${grad.first.toFixed(1)} and settles around ${grad.last.toFixed(2)}.`}
          />
          <MetricChart
            testId="chart-throughput"
            title="Throughput"
            description="Tokens processed per second on one T4."
            data={metrics.map((m) => ({ step: m.step, tps: m.tokens_per_sec }))}
            series={[{ key: 'tps', label: 'Tokens / s', color: FG }]}
            yLabel="Tokens / s"
            yDomain={paddedDomain([tput.min, tput.max], 0.2)}
            yFormat={(v) => Math.round(v).toLocaleString()}
            summary={`Throughput stays between ${Math.round(tput.min).toLocaleString()} and ${Math.round(tput.max).toLocaleString()} tokens per second.`}
          />
          <MetricChart
            testId="chart-mem"
            title="GPU memory"
            description="Peak allocated memory, out of 16 GB."
            data={metrics.map((m) => ({ step: m.step, mem: m.gpu_mem_gb }))}
            series={[{ key: 'mem', label: 'GPU memory (GB)', color: FG }]}
            yLabel="GB"
            yDomain={[0, 16]}
            yFormat={(v) => v.toFixed(0)}
            summary={`GPU memory is flat at about ${mem.max.toFixed(1)} GB of 16 GB.`}
          />
        </div>
      </section>

      <Card>
        <CardHeader>
          <CardTitle>What the curve tells us</CardTitle>
          <CardDescription>An honest read, not a victory lap.</CardDescription>
        </CardHeader>
        <CardContent className="max-w-3xl space-y-2 text-sm">
          {continued ? (
            <>
              <p>
                Run 2 started from the run-1 weights and trained on {formatTokens(Number(summary.tokens_seen))} tokens the first run never
                saw, with the learning rate re-warmed to a lower peak ({formatLr(peak)}). Test loss, measured on the same held-out text as
                run 1, fell from {startLoss.toFixed(2)} to {testLoss.toFixed(2)} (perplexity {Math.exp(startLoss).toFixed(0)} to{' '}
                {Math.exp(testLoss).toFixed(0)}). Total training is now {formatTokens(tokensTotal)} tokens, about 8 per parameter.
              </p>
              <p>
                Test loss was still falling at the end, so more tokens would help further. The standard HellaSwag score barely moved (see
                Evaluation): the loss gain is real, but this model size and budget is still small for that benchmark. The first of its
                two sessions stopped at the time limit and the second resumed from the Hub checkpoint.
              </p>
            </>
          ) : (
            <>
          <p>
            Train loss fell from {loss.first.toFixed(2)} to {loss.last.toFixed(2)} (test {testLoss.toFixed(2)}, perplexity ≈{' '}
            {Math.exp(testLoss).toFixed(0)}) in a single pass over about {formatTokens(Number(summary.tokens_seen))} tokens.
            Train and test losses track closely, so the model is not overfitting.
          </p>
          <p>
            It is still improving when the token budget ends, so the model is undertrained. At roughly 4 tokens per
            parameter it saw far fewer tokens than the ~20 per parameter that scaling studies suggest is compute-optimal
            (about 2.5B tokens for 124M parameters). That is context from the project docs, not something measured here.
          </p>
            </>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Evaluation points</CardTitle>
          <CardDescription>Test loss measured on held-out windows every {String(config.eval_every)} steps.</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableCaption className="sr-only">Evaluation checkpoints during pretraining</TableCaption>
            <TableHeader>
              <TableRow>
                <TableHead scope="col">Step</TableHead>
                <TableHead scope="col" className="text-right">Tokens</TableHead>
                <TableHead scope="col" className="text-right">Train loss</TableHead>
                <TableHead scope="col" className="text-right">Test loss</TableHead>
                <TableHead scope="col" className="text-right">Perplexity</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {evalPoints.map((e) => (
                <TableRow key={e.step}>
                  <TableCell className="tabular-nums">{e.step}</TableCell>
                  <TableCell className="text-right tabular-nums">{formatTokens(e.tokens_seen)}</TableCell>
                  <TableCell className="text-right tabular-nums">{e.train_loss.toFixed(3)}</TableCell>
                  <TableCell className="text-right tabular-nums">{e.test_loss?.toFixed(3)}</TableCell>
                  <TableCell className="text-right tabular-nums">{e.test_loss ? Math.exp(e.test_loss).toFixed(1) : ''}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Training configuration</CardTitle>
          <CardDescription>All {Object.keys(config).length} settings from {continued ? 'train_continue.yaml' : 'train.yaml'}.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <Button variant="outline" size="sm" aria-expanded={showConfig} aria-controls="config-table" onClick={() => setShowConfig((v) => !v)}>
            {showConfig ? 'Hide configuration' : 'Show configuration'}
          </Button>
          {showConfig && (
            <div id="config-table">
              <ConfigTable config={config} />
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}

export function ConfigTable({ config }: { config: Record<string, unknown> }) {
  const scalars = Object.entries(config).filter(([, v]) => typeof v !== 'object' || v === null)
  return (
    <Table>
      <TableCaption className="sr-only">Configuration keys, values and meanings</TableCaption>
      <TableHeader>
        <TableRow>
          <TableHead scope="col">Setting</TableHead>
          <TableHead scope="col">Value</TableHead>
          <TableHead scope="col">What it means</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {scalars.map(([k, v]) => (
          <TableRow key={k}>
            <TableCell className="font-mono text-xs">{k}</TableCell>
            <TableCell className="font-mono text-xs break-all whitespace-normal">{v === null ? 'null' : String(v)}</TableCell>
            <TableCell className="whitespace-normal text-muted-foreground">{CONFIG_HINTS[k] ?? ''}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}
