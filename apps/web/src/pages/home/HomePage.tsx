import { Link } from 'react-router-dom'
import { ArrowUpRight } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useProject } from '@/data/useProject'
import type { StatusItem } from '@/data/types'
import { useExternalLinks } from '@/components/layout/ExternalLinks'

const SECTIONS = [
  { to: '/architecture', title: 'Architecture', desc: 'How a decoder-only transformer turns text into next-token predictions.' },
  { to: '/architecture/model', title: 'This model', desc: 'Layer-by-layer view of SarthLLM and where its parameters live.' },
  { to: '/data', title: 'Data', desc: 'FineWeb-Edu, tokenization and the uint16 shard layout.' },
  { to: '/training', title: 'Training', desc: 'Loss curves, learning rate schedule and throughput.' },
  { to: '/evaluation', title: 'Evaluation', desc: 'Held-out loss, perplexity, HellaSwag and generated samples.' },
  { to: '/playground', title: 'Playground', desc: 'Try the model live: base completion, plus the experimental Editor.' },
]

function stateInfo(item: StatusItem): { label: string; variant: 'default' | 'secondary' | 'outline' } {
  if (item.state === 'done') {
    return /smoke/i.test(item.detail ?? '')
      ? { label: 'Smoke-tested', variant: 'secondary' }
      : { label: 'Done', variant: 'default' }
  }
  return { label: 'Pending', variant: 'outline' }
}

const fmt = (n: unknown) => (typeof n === 'number' ? n.toLocaleString('en-US') : '—')
const fix = (n: unknown, d: number) => (typeof n === 'number' ? n.toFixed(d) : '—')

export default function HomePage() {
  const { project, model, training, evaluation } = useProject()
  const links = useExternalLinks()
  const base = (evaluation.base ?? {}) as Partial<Record<'perplexity' | 'hellaswag_acc' | 'hellaswag_stderr' | 'hellaswag_examples', number>>
  const final = (training.final ?? {}) as { test_loss?: number }

  const stats = [
    { label: 'Parameters', value: fmt(model.parameter_total), note: '12 layers, 12 heads, tied embeddings' },
    {
      label: 'Tokens trained',
      value: fmt(training.summary?.tokens_seen),
      note: `${fmt(training.summary?.steps)} steps on a single T4`,
    },
    { label: 'Test loss', value: fix(final.test_loss, 3), note: 'Held-out cross-entropy' },
    { label: 'Perplexity', value: fix(base.perplexity, 1), note: 'Evaluated on a CPU-sized subset' },
    {
      label: 'HellaSwag',
      value: typeof base.hellaswag_acc === 'number' ? `${(base.hellaswag_acc * 100).toFixed(0)}%` : '—',
      note: `± ${typeof base.hellaswag_stderr === 'number' ? (base.hellaswag_stderr * 100).toFixed(1) : '—'} pts, ${fmt(base.hellaswag_examples)} examples (chance 25%)`,
    },
  ]

  return (
    <div className="space-y-12">
      <section aria-labelledby="hero-title">
        <h1 id="hero-title" className="text-4xl font-semibold tracking-tight text-balance sm:text-5xl">
          {project.name}
        </h1>
        <p className="mt-3 text-xl text-muted-foreground text-pretty">{project.tagline}</p>
        <p className="mt-4 max-w-3xl text-pretty">{project.summary}</p>
      </section>

      <section aria-labelledby="results-title">
        <h2 id="results-title" className="mb-4 text-xl font-semibold">Results at a glance</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {stats.map((s) => (
            <Card key={s.label} data-testid="stat-card">
              <CardHeader>
                <CardDescription>{s.label}</CardDescription>
                <CardTitle className="text-2xl tabular-nums">{s.value}</CardTitle>
              </CardHeader>
              <CardContent className="text-sm text-muted-foreground">{s.note}</CardContent>
            </Card>
          ))}
        </div>
        <p className="mt-3 max-w-3xl text-sm text-muted-foreground">{evaluation.caveat}</p>
      </section>

      <section aria-labelledby="status-title">
        <h2 id="status-title" className="mb-4 text-xl font-semibold">Pipeline status</h2>
        <ol className="divide-y rounded-lg border">
          {project.status.map((item) => {
            const s = stateInfo(item)
            return (
              <li key={item.stage} className="flex flex-wrap items-center gap-x-4 gap-y-1 px-4 py-3">
                <Badge variant={s.variant} className="w-28 justify-center">{s.label}</Badge>
                <span className="font-medium">{item.stage}</span>
                <span className="text-sm text-muted-foreground sm:ml-auto">{item.detail}</span>
              </li>
            )
          })}
        </ol>
      </section>

      <section aria-labelledby="built-title">
        <h2 id="built-title" className="mb-4 text-xl font-semibold">How it was built</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {SECTIONS.map((s) => (
            <Link
              key={s.to}
              to={s.to}
              className="group rounded-xl outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <Card className="h-full transition-colors group-hover:bg-muted/50">
                <CardHeader>
                  <CardTitle className="flex items-center justify-between">
                    {s.title}
                    <ArrowUpRight className="size-4 text-muted-foreground" aria-hidden="true" />
                  </CardTitle>
                  <CardDescription>{s.desc}</CardDescription>
                </CardHeader>
              </Card>
            </Link>
          ))}
        </div>
      </section>

      <section aria-labelledby="links-title">
        <h2 id="links-title" className="mb-4 text-xl font-semibold">Code, weights and live demos</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {links.map((l) => (
            <a
              key={l.href}
              href={l.href}
              target="_blank"
              rel="noreferrer"
              className="group rounded-xl outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
            >
              <Card className="h-full transition-colors group-hover:bg-muted/50">
                <CardHeader>
                  <CardTitle className="flex items-center justify-between text-base">
                    {l.label}
                    <ArrowUpRight className="size-4 text-muted-foreground" aria-hidden="true" />
                  </CardTitle>
                  <CardDescription>{l.note}</CardDescription>
                </CardHeader>
              </Card>
            </a>
          ))}
        </div>
      </section>
    </div>
  )
}
