import { NavLink, Outlet } from 'react-router-dom'
import { ThemeToggle } from './theme'
import { cn } from '@/lib/utils'
import { FooterLinks } from './ExternalLinks'

export const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/architecture', label: 'Pipeline', end: true },
  { to: '/architecture/model', label: 'Model', end: false },
  { to: '/data', label: 'Data', end: false },
  { to: '/training', label: 'Training', end: false },
  { to: '/evaluation', label: 'Evaluation', end: false },
  { to: '/playground', label: 'Playground', end: false },
]

/** Four cells = a token window; the lit one is the next token being predicted. */
function Mark() {
  return (
    <svg viewBox="0 0 20 20" className="size-5" aria-hidden="true">
      <rect x="1" y="1" width="8" height="8" rx="2" fill="currentColor" opacity="0.35" />
      <rect x="11" y="1" width="8" height="8" rx="2" fill="currentColor" opacity="0.55" />
      <rect x="1" y="11" width="8" height="8" rx="2" fill="currentColor" opacity="0.75" />
      <rect x="11" y="11" width="8" height="8" rx="2" fill="var(--primary)" />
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
          <NavLink to="/" className="mr-auto flex items-center gap-2 font-semibold tracking-tight md:mr-0">
            <Mark />
            SarthLLM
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
          <ThemeToggle />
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
