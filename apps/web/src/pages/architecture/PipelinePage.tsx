import { useEffect, useMemo, useState, type KeyboardEvent } from 'react'
import { PageHeader } from '@/components/layout/PageHeader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useProject } from '@/data/useProject'
import { ExplanationPanel, WorkflowDiagram } from '@/features/workflow'
import { LANES, buildSteps } from './pipeline/steps'
import { useStepSelection } from './pipeline/useStepSelection'

const REDUCE_QUERY = '(prefers-reduced-motion: reduce)'

function useSystemReducedMotion() {
  const [reduced, setReduced] = useState(
    () => typeof window.matchMedia === 'function' && window.matchMedia(REDUCE_QUERY).matches,
  )
  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return
    const mq = window.matchMedia(REDUCE_QUERY)
    const onChange = () => setReduced(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return reduced
}

function isTypingTarget(t: EventTarget | null) {
  const el = t as HTMLElement | null
  return !!el && (el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName))
}

export default function PipelinePage() {
  const project = useProject()
  const steps = useMemo(() => buildSteps(project), [project])
  const ids = useMemo(() => steps.map((s) => s.id), [steps])
  const [selectedId, select] = useStepSelection(ids)
  const system = useSystemReducedMotion()
  const [override, setOverride] = useState<boolean | null>(null)
  const reduced = override ?? system

  const index = Math.max(0, ids.indexOf(selectedId))
  const step = steps[index]
  const go = (delta: number) => select(ids[Math.min(ids.length - 1, Math.max(0, index + delta))])

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || isTypingTarget(e.target)) return
    if (e.key === 'ArrowRight') {
      e.preventDefault()
      go(1)
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault()
      go(-1)
    }
  }

  return (
    <div onKeyDown={onKeyDown}>
      <PageHeader
        title="Pipeline"
        description="From raw web text to a served model: select any step to see what we did, why, the numbers behind it and the source files."
      />
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2" role="group" aria-label="Legend">
        <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
          {Object.values(LANES).map((l) => (
            <li key={l.id} className="flex items-center gap-1.5">
              <span aria-hidden className="inline-block size-3 rounded-sm border" style={{ background: l.color }} />
              {l.label}
            </li>
          ))}
        </ul>
        <Badge variant="outline" className="border-dashed">Partial = built, only smoke-tested</Badge>
        <Button
          variant="outline"
          size="sm"
          className="ml-auto"
          aria-pressed={reduced}
          onClick={() => setOverride(!reduced)}
        >
          Reduce motion
        </Button>
      </div>
      <p className="mb-3 text-sm text-muted-foreground">
        Click a step, or use the Previous / Next buttons or the <kbd className="rounded border px-1">←</kbd>{' '}
        <kbd className="rounded border px-1">→</kbd> keys. The URL updates so each step can be linked.
      </p>
      <div className="grid gap-6 lg:grid-cols-3">
        <div
          className="h-[34rem] overflow-hidden rounded-xl border bg-card/40 sm:h-[36rem] lg:col-span-2 lg:h-[38rem]"
          data-testid="workflow-canvas"
        >
          <WorkflowDiagram
            steps={steps}
            lanes={LANES}
            selectedId={step.id}
            onSelect={select}
            reducedMotion={reduced}
            label="Pipeline workflow diagram"
          />
        </div>
        <div className="lg:sticky lg:top-20 lg:max-h-[calc(100dvh-6rem)] lg:self-start lg:overflow-y-auto">
          <ExplanationPanel
            step={step}
            index={index}
            total={steps.length}
            lane={LANES[step.lane]}
            onPrev={() => go(-1)}
            onNext={() => go(1)}
          />
        </div>
      </div>
    </div>
  )
}
