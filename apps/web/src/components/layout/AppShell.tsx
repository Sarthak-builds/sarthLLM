import { NavLink, Outlet } from 'react-router-dom'
import { ThemeToggle } from './theme'
import { cn } from '@/lib/utils'
import { FooterLinks } from './ExternalLinks'
import { ApiStatus } from './ApiStatus'

export const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/architecture', label: 'Pipeline', end: true },
  { to: '/architecture/model', label: 'Model', end: false },
  { to: '/data', label: 'Data', end: false },
  { to: '/training', label: 'Training', end: false },
  { to: '/evaluation', label: 'Evaluation', end: false },
  { to: '/playground', label: 'Playground', end: false },
]

/** The logo icon: a causal attention mask. Each token sees itself (solid green) and the past; the future is empty. */
export function LogoMark({ className = 'size-7' }: { className?: string }) {
  const G = '#16a34a'
  const cell = (x: number, y: number, opacity?: number) => (
    <rect
      key={`${x}-${y}`}
      x={x}
      y={y}
      width="11"
      height="11"
      rx="2.5"
      fill={opacity === undefined ? 'none' : G}
      fillOpacity={opacity}
      stroke={opacity === undefined ? G : undefined}
      strokeOpacity={opacity === undefined ? 0.3 : undefined}
    />
  )
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="#ffffff" />
      <rect x="1" y="1" width="62" height="62" rx="13" fill="none" stroke={G} strokeOpacity="0.35" strokeWidth="2" />
      {cell(10.5, 10.5, 1)}
      {cell(26.5, 10.5)}
      {cell(42.5, 10.5)}
      {cell(10.5, 26.5, 0.45)}
      {cell(26.5, 26.5, 1)}
      {cell(42.5, 26.5)}
      {cell(10.5, 42.5, 0.45)}
      {cell(26.5, 42.5, 0.7)}
      {cell(42.5, 42.5, 1)}
    </svg>
  )
}

export function AppShell() {
  return (
    <div className="min-h-dvh bg-background text-foreground">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-primary-foreground"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b bg-background/95">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <NavLink to="/" className="mr-auto flex items-center gap-2.5 text-lg font-bold tracking-tight md:mr-0">
            <LogoMark />
            <span>
              Sarth<span className="text-[#16a34a] dark:text-[#4ade80]">LLM</span>
            </span>
          </NavLink>
          <nav aria-label="Primary" className="order-last flex w-full gap-1 overflow-x-auto md:order-none md:w-auto md:flex-1">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  cn(
                    'rounded-md px-3 py-1.5 text-sm whitespace-nowrap text-muted-foreground transition-colors hover:text-foreground',
                    isActive && 'bg-accent font-medium text-accent-foreground',
                  )
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
          <div className="flex items-center gap-2">
            <ApiStatus />
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-7xl px-4 py-10 md:py-14">
        <Outlet />
      </main>
      <footer className="border-t">
        <div className="mx-auto max-w-7xl px-4 py-8">
          <FooterLinks />
        </div>
      </footer>
    </div>
  )
}
