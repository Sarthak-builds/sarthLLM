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

export function AppShell() {
  return (
    <div className="min-h-dvh bg-background text-foreground">
      <header className="sticky top-0 z-40 border-b bg-background/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
          <span className="mr-auto font-semibold tracking-tight md:mr-0">SarthLLM</span>
          <nav aria-label="Primary" className="order-last flex w-full gap-1 overflow-x-auto md:order-none md:w-auto md:flex-1">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  cn(
                    'rounded-md px-3 py-1.5 text-sm whitespace-nowrap text-muted-foreground hover:text-foreground',
                    isActive && 'bg-muted font-medium text-foreground',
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
      <main className="mx-auto max-w-7xl px-4 py-8">
        <Outlet />
      </main>
      <footer className="border-t">
        <div className="mx-auto max-w-7xl px-4 py-6">
          <FooterLinks />
        </div>
      </footer>
    </div>
  )
}
