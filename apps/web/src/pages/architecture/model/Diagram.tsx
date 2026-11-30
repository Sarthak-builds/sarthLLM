import { ChevronDown, ChevronRight } from 'lucide-react'
import { cn } from '@/lib/utils'
import { type Stage, type StageId } from './stages'

interface DiagramProps {
  stages: Stage[]
  selected: StageId
  blockOpen: boolean
  onSelect: (id: StageId) => void
}

function StageButton({
  stage,
  active,
  onSelect,
  nested,
}: {
  stage: Stage
  active: boolean
  onSelect: (id: StageId) => void
  nested?: boolean
}) {
  return (
    <button
      type="button"
      onClick={() => onSelect(stage.id)}
      aria-current={active ? 'step' : undefined}
      data-stage={stage.id}
      className={cn(
        'flex w-full flex-col items-start rounded-lg border bg-card px-3 py-2 text-left text-sm outline-none transition-colors',
        'hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50',
        nested && 'bg-background',
        active && 'border-primary bg-muted ring-1 ring-primary',
      )}
    >
      <span className="font-medium">{stage.label}</span>
      <span className="text-xs text-muted-foreground">{stage.short}</span>
    </button>
  )
}

export function Diagram({ stages, selected, blockOpen, onSelect }: DiagramProps) {
  const top = stages.filter((s) => !s.parent)
  const inner = stages.filter((s) => s.parent === 'block')
  return (
    <nav aria-label="Model stages">
      <ol className="flex flex-col">
        {top.map((stage, i) => (
          <li key={stage.id} className="flex flex-col">
            {i > 0 && (
              <span aria-hidden="true" className="mx-auto h-4 w-px bg-border" />
            )}
            {stage.id === 'block' ? (
              <div
                className={cn(
                  'rounded-xl border border-dashed p-2',
                  blockOpen && 'bg-muted/40',
                )}
              >
                <button
                  type="button"
                  onClick={() => onSelect('block')}
                  aria-expanded={blockOpen}
                  aria-controls={blockOpen ? 'block-inner' : undefined}
                  aria-current={selected === 'block' ? 'step' : undefined}
                  data-stage="block"
                  className={cn(
                    'flex w-full items-center gap-2 rounded-lg border bg-card px-3 py-2 text-left text-sm outline-none transition-colors',
                    'hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50',
                    selected === 'block' && 'border-primary bg-muted ring-1 ring-primary',
                  )}
                >
                  {blockOpen ? (
                    <ChevronDown className="size-4 shrink-0" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="size-4 shrink-0" aria-hidden="true" />
                  )}
                  <span className="flex flex-col">
                    <span className="font-medium">{stage.label}</span>
                    <span className="text-xs text-muted-foreground">
                      {blockOpen ? 'click to collapse' : 'click to expand'}
                    </span>
                  </span>
                </button>
                {blockOpen && (
                  <ol id="block-inner" aria-label="Inside one transformer block" className="mt-2 flex flex-col pl-3">
                    {inner.map((s, j) => (
                      <li key={s.id} className="flex flex-col">
                        {j > 0 && <span aria-hidden="true" className="mx-auto h-3 w-px bg-border" />}
                        <StageButton stage={s} active={selected === s.id} onSelect={onSelect} nested />
                      </li>
                    ))}
                  </ol>
                )}
              </div>
            ) : (
              <StageButton stage={stage} active={selected === stage.id} onSelect={onSelect} />
            )}
          </li>
        ))}
      </ol>
    </nav>
  )
}
