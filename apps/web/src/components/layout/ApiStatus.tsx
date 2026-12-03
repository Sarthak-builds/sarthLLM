import { Link } from 'react-router-dom'
import { useApiStatus } from '@/lib/useApiStatus'
import { cn } from '@/lib/utils'

const COPY = {
  checking: { label: 'Checking model', title: 'Looking for the model server' },
  online: { label: 'Model online', title: 'The model server is reachable: the playground works' },
  offline: {
    label: 'Model offline',
    title: 'The model runs on the maintainer\'s computer and is only online during live sessions',
  },
} as const

/** Header pill: is the model server reachable right now? Links to the playground. */
export function ApiStatus() {
  const { state } = useApiStatus()
  const copy = COPY[state]
  return (
    <Link
      to="/playground"
      title={copy.title}
      data-testid="api-status"
      data-state={state}
      className="inline-flex items-center gap-2 rounded-md border px-2.5 py-1.5 text-sm text-muted-foreground transition-colors hover:text-foreground"
    >
      <span
        aria-hidden="true"
        className={cn(
          'size-2 rounded-full',
          state === 'online' && 'bg-good',
          state === 'offline' && 'bg-chart-3',
          state === 'checking' && 'bg-muted-foreground/60',
        )}
      />
      <span aria-live="polite">{copy.label}</span>
    </Link>
  )
}
