import { Link } from 'react-router-dom'
import { ArrowUpRight, CheckIcon, CircleDashedIcon, TriangleAlertIcon } from 'lucide-react'
import { useProject } from '@/data/useProject'
import type { StatusItem } from '@/data/types'
import { useExternalLinks } from '@/components/layout/ExternalLinks'
import { cn } from '@/lib/utils'
import { HeroAnimation } from './HeroAnimation'

const SECTIONS = [
  { to: '/architecture', title: 'Pipeline', desc: 'Thirteen steps from raw web text to a served model. Click any step for what, why and the numbers.' },
  { to: '/architecture/model', title: 'Model', desc: 'The transformer block by block, and where the 124M parameters live.' },
  { to: '/data', title: 'Data', desc: 'FineWeb-Edu, tokenization and the uint16 shard layout.' },
  { to: '/training', title: 'Training', desc: 'Loss curves, learning-rate schedule and throughput for both runs.' },
  { to: '/evaluation', title: 'Evaluation', desc: 'Held-out loss, perplexity, HellaSwag, the Editor against its baselines, and sample text.' },
  { to: '/playground', title: 'Playground', desc: 'Generate with the model whenever the header shows Model online.' },
]

function stateInfo(item: StatusItem): { label: string; tone: 'done' | 'smoke' | 'pending' } {
  if (item.state === 'done') {
    return /smoke/i.test(item.detail ?? '') ? { label: 'Smoke-tested', tone: 'smoke' } : { label: 'Done', tone: 'done' }
  }
  return { label: 'Pending', tone: 'pending' }
}

const fmt = (n: unknown) => (typeof n === 'number' ? n.toLocaleString('en-US') : '—')
const fix = (n: unknown, d: number) => (typeof n === 'number' ? n.toFixed(d) : '—')

type Scores = { cer?: number; failure_rate?: number; n?: number }

export default function HomePage() {
  const { project, model, training, evaluation } = useProject()
  const links = useExternalLinks()
  const continued = training.continued
  const latestEval = continued && Object.keys(evaluation.base_continued ?? {}).length > 0 ? evaluation.base_continued : evaluation.base
  const base = (latestEval ?? {}) as Partial<Record<'perplexity' | 'hellaswag_acc' | 'hellaswag_stderr' | 'hellaswag_examples', number>>
  const final = (continued?.final ?? training.final ?? {}) as { test_loss?: number }
  const totalSteps = Number(training.summary?.steps ?? 0) + Number(continued?.summary?.steps ?? 0)
  const sft = (evaluation.sft_final ?? {}) as { model?: Scores; baseline_copy?: Scores; n?: number }
  const editorCer = sft.model?.cer
  const copyCer = sft.baseline_copy?.cer
  const hasEditor = typeof editorCer === 'number' && typeof copyCer === 'number'
  const maxCer = hasEditor ? Math.max(editorCer, copyCer, 0.01) : 1
  const editorWorse = hasEditor && editorCer > copyCer
  const guardedCer = (evaluation.sft_final as { model_guarded?: Scores } | undefined)?.model_guarded?.cer

  const readout = [
    { label: 'Parameters', value: fmt(model.parameter_total), note: '12 layers, 12 heads, 768 dims, tied embeddings' },
    { label: 'Tokens trained', value: fmt(continued?.summary?.tokens_total ?? training.summary?.tokens_seen), note: `${fmt(totalSteps)} steps${continued ? ' in two runs' : ''} on a free Kaggle T4` },
    { label: 'Test loss', value: fix(final.test_loss, 3), note: 'Held-out cross-entropy; starts at 10.8 for random guessing' },
    { label: 'Perplexity', value: fix(base.perplexity, 1), note: 'Standalone, on a CPU-sized subset' },
    {
      label: 'HellaSwag',
      value: typeof base.hellaswag_acc === 'number' ? `${(base.hellaswag_acc * 100).toFixed(0)}%` : '—',
      note: `± ${typeof base.hellaswag_stderr === 'number' ? (base.hellaswag_stderr * 100).toFixed(1) : '—'} pts, ${fmt(base.hellaswag_examples)} examples; chance is 25%`,
    },
  ]

  return (
    <div className="space-y-16">
      <section aria-labelledby="hero-title" className="grid gap-10 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] lg:items-start">
        <div>
          <h1 id="hero-title" className="text-5xl font-semibold text-balance sm:text-6xl">
            {project.name}
          </h1>
          <p className="mt-4 max-w-xl text-xl text-foreground/90 text-pretty">{project.tagline}</p>
          <p className="mt-4 max-w-xl text-muted-foreground text-pretty">{project.summary}</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              to="/architecture"
              className="inline-flex h-10 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground transition-opacity hover:opacity-90"
            >
              Walk through the pipeline
              <ArrowUpRight className="size-4" aria-hidden="true" />
            </Link>
            <Link
              to="/evaluation"
              className="inline-flex h-10 items-center rounded-lg border px-4 text-sm font-medium transition-colors hover:bg-muted"
            >
              See the results
            </Link>
          </div>
          <div className="mt-8 max-w-xl">
            <HeroAnimation />
          </div>
        </div>

        <section aria-labelledby="results-title" className="rounded-xl border bg-card">
          <h2 id="results-title" className="border-b px-4 py-3 text-sm font-medium text-muted-foreground">
            Base model, measured
          </h2>
          <dl className="divide-y">
            {readout.map((s) => (
              <div key={s.label} data-testid="stat-card" className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 px-4 py-3">
                <dt className="text-sm text-muted-foreground">{s.label}</dt>
                <dd className="text-right font-mono text-lg font-medium tabular-nums">{s.value}</dd>
                <dd className="col-span-2 text-[13px] text-muted-foreground/90">{s.note}</dd>
              </div>
            ))}
          </dl>
          <p className="border-t px-4 py-3 text-[13px] text-muted-foreground">{evaluation.caveat}</p>
        </section>
      </section>

      <section aria-labelledby="problem-title">
        <h2 id="problem-title" className="mb-4 text-2xl font-semibold">Problem statement</h2>
        <div className="grid gap-px overflow-hidden rounded-xl border bg-border md:grid-cols-3">
          {[
            {
              k: 'The goal',
              t: 'Build a language model end to end, on free compute.',
              d: `Train a ${fmt(model.parameter_total)}-parameter GPT-2-small from scratch on FineWeb-Edu with one free Kaggle T4, then fine-tune it into a text-cleanup Editor. Every step is written by hand and measured.`,
            },
            {
              k: 'What is wrong',
              t: 'The results are modest, and the Editor is not useful yet.',
              d: `${fmt(continued?.summary?.tokens_total ?? training.summary?.tokens_seen)} training tokens is about 8 per parameter, well under the ~20 a model this size wants. Held-out loss is ${fix(final.test_loss, 2)}, HellaSwag sits at chance plus a few points, greedy text loops${hasEditor && editorWorse ? ', and the Editor is further from the clean text than simply copying the input' : ''}.`,
            },
            {
              k: 'What fixes it',
              t: 'Fix the task and the measurement before buying more compute.',
              d: 'Score on the full benchmarks, replace the free-rewrite Editor with copy-first editing plus a strict fallback, fix decoding, and only then train on more fresh tokens.',
            },
          ].map((c) => (
            <div key={c.k} className="bg-card p-5">
              <p className="font-mono text-xs tracking-wider text-muted-foreground uppercase">{c.k}</p>
              <h3 className="mt-2 text-lg leading-snug font-semibold text-balance">{c.t}</h3>
              <p className="mt-2 text-sm text-muted-foreground text-pretty">{c.d}</p>
            </div>
          ))}
        </div>
      </section>

      {hasEditor && (
        <section aria-labelledby="editor-title" className={cn('rounded-xl border bg-card p-5 sm:p-6', editorWorse && 'border-warn/40')}>
          <div className="flex items-start gap-3">
            {editorWorse ? (
              <TriangleAlertIcon className="mt-1 size-5 shrink-0 text-warn" aria-hidden="true" />
            ) : (
              <CheckIcon className="mt-1 size-5 shrink-0 text-good" aria-hidden="true" />
            )}
            <div className="min-w-0 flex-1">
              <h2 id="editor-title" className="text-xl font-semibold">
                {editorWorse ? 'The Editor does not work yet' : 'The Editor beats copying the input'}
              </h2>
              <p className="mt-1 max-w-2xl text-muted-foreground">
                {editorWorse
                  ? `The text-cleanup fine-tune finished training, but on ${sft.n ?? 20} test examples its output is further from the clean text than the unedited input is.`
                  : `On ${sft.n ?? 20} test examples the fine-tuned Editor ends up closer to the clean text than the unedited input is, but it still makes mistakes and is not reliable.`}{' '}
                Lower character error rate (CER) is better.
                {guardedCer !== undefined && (
                  <> The playground adds a safety check that returns your input unchanged when the draft looks unreliable; it lowers the Editor&apos;s CER to {fix(guardedCer, 2)}.</>
                )}
              </p>
              <div className="mt-5 space-y-3" role="img" aria-label={`Character error rate: Editor ${fix(editorCer, 2)}, copy input ${fix(copyCer, 2)}`}>
                {[
                  { label: 'Editor (fine-tuned)', value: editorCer, tone: 'bg-chart-3' },
                  { label: 'Copy the input', value: copyCer, tone: 'bg-chart-4' },
                ].map((row) => (
                  <div key={row.label} className="grid grid-cols-[8.5rem_minmax(0,1fr)_3rem] items-center gap-3 text-sm">
                    <span className="text-muted-foreground">{row.label}</span>
                    <span className="h-3 rounded-sm bg-muted">
                      <span className={cn('block h-full rounded-sm', row.tone)} style={{ width: `${Math.max(2, (row.value! / maxCer) * 100)}%` }} />
                    </span>
                    <span className="text-right font-mono tabular-nums">{fix(row.value, 2)}</span>
                  </div>
                ))}
              </div>
              <Link to="/evaluation" className="mt-5 inline-flex items-center gap-1 text-sm text-primary underline-offset-4 hover:underline">
                Why, and what was fixed along the way
                <ArrowUpRight className="size-3.5" aria-hidden="true" />
              </Link>
            </div>
          </div>
        </section>
      )}

      <section aria-labelledby="status-title">
        <h2 id="status-title" className="mb-4 text-2xl font-semibold">Pipeline status</h2>
        <ol className="divide-y rounded-xl border bg-card">
          {project.status.map((item) => {
            const s = stateInfo(item)
            const Icon = s.tone === 'done' ? CheckIcon : s.tone === 'smoke' ? CircleDashedIcon : CircleDashedIcon
            return (
              <li key={item.stage} className="grid grid-cols-[auto_minmax(0,1fr)] items-baseline gap-x-3 gap-y-0.5 px-4 py-3 sm:grid-cols-[8.5rem_14rem_minmax(0,1fr)]">
                <span
                  className={cn(
                    'inline-flex items-center gap-1.5 text-sm',
                    s.tone === 'done' && 'text-good',
                    s.tone === 'smoke' && 'text-warn',
                    s.tone === 'pending' && 'text-muted-foreground',
                  )}
                >
                  <Icon className="size-4" aria-hidden="true" />
                  {s.label}
                </span>
                <span className="font-medium">{item.stage}</span>
                <span className="col-start-2 text-sm text-muted-foreground sm:col-start-auto">{item.detail}</span>
              </li>
            )
          })}
        </ol>
      </section>

      <section aria-labelledby="built-title">
        <h2 id="built-title" className="mb-4 text-2xl font-semibold">How it was built</h2>
        <ul className="divide-y rounded-xl border bg-card">
          {SECTIONS.map((s) => (
            <li key={s.to}>
              <Link to={s.to} className="group grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 px-4 py-4 transition-colors hover:bg-muted/60 sm:grid-cols-[9rem_minmax(0,1fr)_auto]">
                <span className="font-medium">{s.title}</span>
                <span className="col-start-1 row-start-2 text-sm text-muted-foreground sm:col-start-2 sm:row-start-1">{s.desc}</span>
                <ArrowUpRight className="size-4 text-muted-foreground transition-colors group-hover:text-primary" aria-hidden="true" />
              </Link>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="links-title">
        <h2 id="links-title" className="mb-4 text-2xl font-semibold">Code, weights and live demos</h2>
        <ul className="grid gap-x-8 sm:grid-cols-2">
          {links.map((l) => (
            <li key={l.href} className="border-b last:border-b-0 sm:[&:nth-last-child(2):nth-child(odd)]:border-b-0">
              <a href={l.href} target="_blank" rel="noreferrer" className="group flex items-center justify-between gap-4 py-3">
                <span>
                  <span className="block font-medium group-hover:text-primary">{l.label}</span>
                  <span className="block text-sm text-muted-foreground">{l.note}</span>
                </span>
                <ArrowUpRight className="size-4 shrink-0 text-muted-foreground group-hover:text-primary" aria-hidden="true" />
              </a>
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
