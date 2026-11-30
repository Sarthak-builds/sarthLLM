import { NavLink, Outlet } from 'react-router-dom'
import { ThemeToggle } from './theme'
import { cn } from '@/lib/utils'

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
        <div className="mx-auto flex max-w-7xl items-center gap-4 px-4 py-3">
          <span className="font-semibold tracking-tight">SarthLLM</span>
          <nav aria-label="Primary" className="flex flex-1 gap-1 overflow-x-auto">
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
    </div>
  )
}
