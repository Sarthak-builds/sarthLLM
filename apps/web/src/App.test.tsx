import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import App from './App'
import { NAV } from '@/components/layout/AppShell'

describe('App', () => {
  it('renders nav for every route', () => {
    render(
      <MemoryRouter>
        <App />
      </MemoryRouter>,
    )
    for (const item of NAV) {
      expect(screen.getByRole('link', { name: item.label })).toBeInTheDocument()
    }
  })

  it('renders the overview page heading', () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByRole('heading', { level: 1, name: 'SarthLLM' })).toBeInTheDocument()
  })
})
