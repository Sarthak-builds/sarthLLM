import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useProject } from '@/data/useProject'
import { SFT_TASK_DOCS, diffTarget, fmt, pct } from './lib'

const MIX_SHADES = ['bg-chart-1', 'bg-chart-2', 'bg-chart-3', 'bg-chart-4', 'bg-chart-5']

function MixBar() {
  const { sft } = useProject()
  const mix = Object.entries((sft.config.mix ?? {}) as Record<string, number>)
  return (
    <Card>
      <CardHeader>
        <CardTitle>Task mix</CardTitle>
        <CardDescription>Share of training examples drawn from each task.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div
          role="img"
          aria-label={`Task mix: ${mix.map(([k, v]) => `${k} ${pct(v, 0)}`).join(', ')}`}
          className="flex h-8 overflow-hidden rounded-md border"
        >
          {mix.map(([k, v], i) => (
            <div key={k} className={MIX_SHADES[i % MIX_SHADES.length]} style={{ width: `${v * 100}%` }} />
          ))}
        </div>
        <ul className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-5">
          {mix.map(([k, v], i) => (
            <li key={k} className="flex items-center gap-1.5">
              <span className={`size-3 shrink-0 rounded-sm border ${MIX_SHADES[i % MIX_SHADES.length]}`} />
              <span className="capitalize">{k}</span>
              <span className="ml-auto tabular-nums text-muted-foreground">{pct(v, 0)}</span>
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  )
}

function Diff({ input, target }: { input: string; target: string }) {
  return (
    <p className="font-mono text-xs break-words whitespace-pre-wrap">
      {diffTarget(input, target).map((p, i) =>
        p.changed ? (
          <mark key={i} className="rounded-sm bg-primary/15 px-0.5 text-foreground underline decoration-primary/60 underline-offset-2">
            {p.text}
          </mark>
        ) : (
          <span key={i}>{p.text}</span>
        ),
      )}
    </p>
  )
}

function TaskExamples() {
  const { sft } = useProject()
  return (
    <section aria-labelledby="tasks-h" className="space-y-3">
      <div>
        <h2 id="tasks-h" className="text-lg font-semibold">
          The five tasks
        </h2>
        <p className="text-sm text-muted-foreground">
          Each task corrupts clean text; the target is always the original. Examples are illustrative; highlights mark
          what the model must change.
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {sft.tasks.map((t) => {
          const doc = SFT_TASK_DOCS[t.task]
          return (
            <Card key={t.task}>
              <CardHeader>
                <CardTitle className="capitalize">{doc?.label ?? t.task}</CardTitle>
                <CardDescription>{doc?.blurb ?? t.input}</CardDescription>
              </CardHeader>
              {(

                <CardContent className="space-y-3">
                  <div>
                    <div className="mb-1 text-xs font-medium text-muted-foreground">Input (corrupted)</div>
                    <p className="rounded-md bg-muted px-2 py-1.5 font-mono text-xs break-words whitespace-pre-wrap">
                      {doc?.input ?? t.input}
                    </p>
                  </div>
                  <div>
                    <div className="mb-1 text-xs font-medium text-muted-foreground">Target (changes highlighted)</div>
                    <div className="rounded-md border px-2 py-1.5">
                      <Diff input={doc?.input ?? t.input} target={doc?.target ?? t.target} />
                    </div>
                  </div>
                </CardContent>
              )}
            </Card>
          )
        })}
      </div>
    </section>
  )
}

const TEMPLATE = `Below is an instruction that describes a task, paired with an input
that provides further context. Write a response that appropriately
completes the request.

### Instruction:
{instruction}

### Input:
{corrupted text}

### Response:
`

function Template() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Prompt template</CardTitle>
        <CardDescription>
          Alpaca-style. Loss is computed only on the response and the end-of-text token; the instruction and input are
          context the model reads but is not trained to reproduce.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <pre className="overflow-x-auto rounded-md bg-muted p-3 font-mono text-xs leading-relaxed">
          {TEMPLATE}
          <mark className="bg-primary/15 text-foreground">{'{original text}<|endoftext|>'}</mark>
        </pre>
        <p className="mt-2 text-xs text-muted-foreground">
          <mark className="bg-primary/15 px-1 text-foreground">Highlighted</mark> = tokens that contribute to the loss.
        </p>
      </CardContent>
    </Card>
  )
}

function Sizes() {
  const { sft } = useProject()
  const planned = (sft.config.sizes ?? {}) as Record<string, number>
  const counts = (sft.meta.counts ?? {}) as Record<string, number>
  const trainCount = Math.max(counts.train ?? 0, sft.run?.examples_seen ?? 0)
  const isSmoke = trainCount < (planned.train ?? 0)
  const rows = [
    { label: 'Train', actual: trainCount, planned: planned.train ?? 0 },
    { label: 'Validation', actual: counts.val ?? 0, planned: planned.val ?? 0 },
    { label: 'Test', actual: counts.test ?? 0, planned: (planned.test_per_task ?? 0) * 4 + (planned.test_identity ?? 0) },
  ]
  return (
    <Card>
      <CardHeader>
        <CardTitle>Dataset size</CardTitle>
        <CardDescription>
          {isSmoke
            ? `Honest status: the files built so far are smoke-test sized. The config targets ${fmt(planned.train ?? 0)} train examples; the numbers below are what actually exists.`
            : 'The numbers below match the config targets.'}
        </CardDescription>
      </CardHeader>
      <CardContent className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {rows.map((r) => (
          <div key={r.label} className="rounded-lg border p-3">
            <div className="text-sm text-muted-foreground">{r.label}</div>
            <div className="text-2xl font-semibold tabular-nums">{fmt(r.actual)}</div>
            <Badge variant="outline" className="mt-1">
              config target {fmt(r.planned)}
            </Badge>
          </div>
        ))}
      </CardContent>
    </Card>
  )
}

export function SftTab() {
  return (
    <div className="space-y-6">
      <MixBar />
      <TaskExamples />
      <Template />
      <Sizes />
      <p className="text-sm text-muted-foreground">
        The clean source text is cut into chunks from the pretraining data: SFT train and validation chunks come from
        the pretraining <strong>train</strong> windows, and SFT test chunks come from the held-out pretraining{' '}
        <strong>test</strong> windows, so the model is never evaluated on text it saw.
      </p>
    </div>
  )
}
