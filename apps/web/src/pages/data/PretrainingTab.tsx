import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { useProject } from '@/data/useProject'
import { CONFIG_DOCS, fmt, pct, pctFloor, shardUsage } from './lib'

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <Card size="sm">
      <CardHeader>
        <CardDescription>{label}</CardDescription>
        <CardTitle className="text-xl tabular-nums break-words">{value}</CardTitle>
      </CardHeader>
      {hint && <CardContent className="text-xs text-muted-foreground">{hint}</CardContent>}
    </Card>
  )
}

function shardTitle(s: ReturnType<typeof shardUsage>[number]) {
  const state = s.state === 'unused' ? 'not used' : s.state === 'full' ? 'fully used' : `${pctFloor(s.used / s.tokens)} used`
  return `${s.file}: ${fmt(s.tokens)} tokens (${state})`
}

function ShardStrip() {
  const { data } = useProject()
  const twoRuns = data.tokens_used_run1 !== undefined && data.tokens_used_run1 < data.tokens_used
  const usage = shardUsage(data.shards, data.tokens_used, data.tokens_used_run1 ?? data.tokens_used)
  const total = data.shards.reduce((a, s) => a + s.tokens, 0)
  const touched = usage.filter((s) => s.state !== 'unused').length
  return (
    <Card>
      <CardHeader>
        <CardTitle>Shards</CardTitle>
        <CardDescription>
          {fmt(data.total_tokens_built)} tokens stored as {data.shards.length} files. Training reads the stream in
          order, so it touches {touched} of {data.shards.length} shards
          {twoRuns
            ? `: run 1 read the first ${fmt(data.tokens_used_run1 ?? 0)} tokens and run 2 continued on the rest, up to the ${fmt(data.tokens_used)} token budget${data.tokens_trained ? ` (${fmt(data.tokens_trained)} tokens trained on in total)` : ''}.`
            : ` and stops at the ${fmt(data.tokens_used)} token budget.`}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <ol className="flex gap-1" aria-label="Shard sizes in tokens">
          {usage.map((s) => (
            <li key={s.file} style={{ flexGrow: total ? s.tokens / total : 1, flexBasis: 0 }} className="min-w-0" title={shardTitle(s)}>
              <div className="relative h-12 overflow-hidden rounded-md border bg-muted">
                <div className="absolute inset-y-0 left-0 bg-primary/45" style={{ width: `${s.tokens ? (s.used / s.tokens) * 100 : 0}%` }} />
                <div className="absolute inset-y-0 left-0 bg-primary" style={{ width: `${s.tokens ? (s.usedFirst / s.tokens) * 100 : 0}%` }} />
              </div>
              <div className="mt-1 text-center text-[10px] leading-tight text-muted-foreground">
                <span className="sm:hidden">{s.file.match(/\d+/)?.[0]}</span>
                <span className="hidden sm:inline">{s.file.replace('.bin', '')}</span>
              </div>
            </li>
          ))}
        </ol>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-sm bg-primary" />
            {twoRuns ? 'read by run 1' : 'used by the budget'}
          </span>
          {twoRuns && (
            <span className="flex items-center gap-1.5">
              <span className="size-3 rounded-sm bg-primary/45" />
              read by run 2
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-sm border bg-muted" />
            unused
          </span>
        </div>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>File</TableHead>
              <TableHead className="text-right">Tokens</TableHead>
              <TableHead className="text-right">Used</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {usage.map((s) => (
              <TableRow key={s.file}>
                <TableCell className="font-mono text-xs">{s.file}</TableCell>
                <TableCell className="text-right tabular-nums">{fmt(s.tokens)}</TableCell>
                <TableCell className="text-right">
                  {s.state === 'full' && <Badge>fully used</Badge>}
                  {s.state === 'partial' && <Badge variant="secondary">{pctFloor(s.used / s.tokens)} used</Badge>}
                  {s.state === 'unused' && <Badge variant="outline">unused</Badge>}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}

function SplitBar() {
  const { data } = useProject()
  const trainShare = data.windows ? data.train_windows / data.windows : 0
  return (
    <Card>
      <CardHeader>
        <CardTitle>Train / test split</CardTitle>
        <CardDescription>
          The first run&apos;s {fmt(data.windows)} windows are shuffled with a fixed seed and split about 99 / 1. Test windows are
          never trained on{data.windows_run2 ? `; run 2 trains on the ${fmt(data.windows_run2)} windows after them and is scored on the same test windows` : ''}.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div
          role="img"
          aria-label={`Train ${pct(trainShare, 2)}, test ${pct(1 - trainShare, 2)}`}
          className="flex h-8 overflow-hidden rounded-md border"
        >
          <div className="bg-primary" style={{ width: `${trainShare * 100}%` }} />
          <div className="min-w-1 flex-1 bg-chart-2" />
        </div>
        <dl className="grid grid-cols-2 gap-3 text-sm">
          <div>
            <dt className="flex items-center gap-1.5 text-muted-foreground">
              <span className="size-3 rounded-sm bg-primary" />
              Train
            </dt>
            <dd className="tabular-nums">
              {fmt(data.train_windows)} · {pct(trainShare, 2)}
            </dd>
          </div>
          <div>
            <dt className="flex items-center gap-1.5 text-muted-foreground">
              <span className="size-3 rounded-sm bg-chart-2" />
              Test
            </dt>
            <dd className="tabular-nums">
              {fmt(data.test_windows)} · {pct(1 - trainShare, 2)}
            </dd>
          </div>
        </dl>
      </CardContent>
    </Card>
  )
}

const EXAMPLE = ['The', ' cat', ' sat', ' on', ' the', ' mat', '.', '<|endoftext|>']

function WindowIllustration() {
  const inputs = EXAMPLE.slice(0, -1)
  const targets = EXAMPLE.slice(1)
  const cell = 'rounded border px-1.5 py-1 font-mono text-xs whitespace-pre'
  return (
    <Card>
      <CardHeader>
        <CardTitle>One window: inputs and shifted targets</CardTitle>
        <CardDescription>
          Each window is 1,024 consecutive tokens used as inputs, plus the same tokens shifted left by one as targets. At
          every position the model predicts the next token. Shown here with 7 example tokens instead of 1,024.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-2 overflow-x-auto">
        <div className="flex w-max items-center gap-1" data-testid="window-inputs">
          <span className="w-16 shrink-0 text-xs text-muted-foreground">inputs</span>
          {inputs.map((t, i) => (
            <span key={i} className={`${cell} bg-muted`}>
              {t}
            </span>
          ))}
        </div>
        <div className="flex w-max items-center gap-1 text-muted-foreground" aria-hidden>
          <span className="w-16 shrink-0" />
          {inputs.map((_, i) => (
            <span key={i} className="min-w-[2.5rem] text-center text-xs">
              ↓
            </span>
          ))}
        </div>
        <div className="flex w-max items-center gap-1" data-testid="window-targets">
          <span className="w-16 shrink-0 text-xs text-muted-foreground">targets</span>
          {targets.map((t, i) => (
            <span key={i} className={`${cell} bg-primary/10`}>
              {t}
            </span>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}

export function PretrainingTab() {
  const { data } = useProject()
  return (
    <div className="space-y-6">
      <section aria-label="Key numbers" className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Documents" value={fmt(data.docs_consumed)} hint="after dropping short ones" />
        <Stat label="Tokens built" value={fmt(data.total_tokens_built)} />
        <Stat
          label="Tokens used"
          value={fmt(data.tokens_used)}
          hint={data.tokens_trained ? `budget over two runs; ${fmt(data.tokens_trained)} trained on` : 'training budget'}
        />
        <Stat
          label="Windows"
          value={fmt(data.windows)}
          hint={data.windows_run2 ? `1,024 tokens each; run 1. Run 2 adds ${fmt(data.windows_run2)}` : '1,024 tokens each'}
        />
        <Stat label="Token dtype" value={data.dtype} hint="2 bytes per token" />
        <Stat label="Tokenizer" value={data.tokenizer} />
        <Stat label="License" value={data.license} />
        <Stat label="Source" value={data.source} />
      </section>

      <Card>
        <CardHeader>
          <CardTitle>How the data was built</CardTitle>
        </CardHeader>
        <CardContent>
          <ol className="list-decimal space-y-1 pl-5 text-sm">
            {data.flow.map((step, i) => (
              <li key={i}>{String(step)}</li>
            ))}
          </ol>
        </CardContent>
      </Card>

      <ShardStrip />

      <div className="grid items-start gap-6 lg:grid-cols-2">
        <SplitBar />
        <Card>
          <CardHeader>
            <CardTitle>Build config (data.yaml)</CardTitle>
            <CardDescription>Settings used to download and tokenize the corpus.</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Key</TableHead>
                  <TableHead>Value</TableHead>
                  <TableHead>Meaning</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {Object.entries(data.config).map(([k, v]) => (
                  <TableRow key={k}>
                    <TableCell className="font-mono text-xs">{k}</TableCell>
                    <TableCell className="font-mono text-xs break-all whitespace-normal tabular-nums">
                      {typeof v === 'number' ? fmt(v) : String(v)}
                    </TableCell>
                    <TableCell className="whitespace-normal text-muted-foreground">{CONFIG_DOCS[k] ?? ''}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>

      <WindowIllustration />
    </div>
  )
}
