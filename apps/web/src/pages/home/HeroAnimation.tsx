import { useEffect, useState } from 'react'
import { cn } from '@/lib/utils'

const TOKENS = ['The', ' model', ' sees', ' only', ' the', ' past', '.']
const TICK_MS = 650
const HOLD_TICKS = 3

function usePrefersReducedMotion() {
  const [reduced, setReduced] = useState(() => typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    if (!mq) return
    const on = () => setReduced(mq.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return reduced
}

/**
 * A tiny loop of what the model does: tokens appear one at a time while a causal attention mask fills row by row.
 * Each new token attends to itself and the past; the upper triangle stays empty. Static when motion is reduced.
 */
export function HeroAnimation() {
  const reduced = usePrefersReducedMotion()
  const n = TOKENS.length
  const [step, setStep] = useState(0)

  useEffect(() => {
    if (reduced) return
    const id = window.setInterval(() => setStep((s) => (s + 1) % (n + HOLD_TICKS)), TICK_MS)
    return () => window.clearInterval(id)
  }, [reduced, n])

  const shown = reduced ? n : Math.min(step + 1, n)
  const active = shown - 1

  return (
    <figure
      className="rounded-xl border bg-card p-4"
      aria-label="Animation: tokens appear one at a time while a causal attention mask fills row by row"
    >
      <div className="font-mono text-sm leading-7 sm:text-base" aria-hidden="true">
        {TOKENS.slice(0, shown).map((t, i) => (
          <span
            key={i}
            className={cn(
              'whitespace-pre rounded-sm px-0.5 transition-colors duration-300',
              i === active && !reduced ? 'bg-foreground text-background' : 'text-foreground',
            )}
          >
            {t}
          </span>
        ))}
        {!reduced && <span className="ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 animate-pulse bg-foreground" />}
      </div>
      <div
        className="mt-4 grid gap-1"
        style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))`, maxWidth: `${n * 2.1}rem` }}
        aria-hidden="true"
      >
        {Array.from({ length: n * n }, (_, k) => {
          const r = Math.floor(k / n)
          const c = k % n
          const visible = r < shown && c <= r
          const current = r === active
          return (
            <span
              key={k}
              className={cn(
                'aspect-square rounded-[3px] border transition-all duration-300',
                visible ? 'border-foreground bg-foreground' : 'border-foreground/15 bg-transparent',
                visible && !current && (c === r ? '' : 'opacity-40'),
              )}
              style={visible && !current && c !== r ? { opacity: 0.15 + (c / Math.max(r, 1)) * 0.35 } : undefined}
            />
          )
        })}
      </div>
      <figcaption className="mt-3 text-[13px] text-muted-foreground">
        Each token attends to itself and the past. The empty upper triangle is the future the model is not allowed to see.
      </figcaption>
    </figure>
  )
}
