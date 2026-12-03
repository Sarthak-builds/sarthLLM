import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import { ApiStatus } from './ApiStatus'

afterEach(() => vi.unstubAllGlobals())

function renderPill() {
  return render(
    <MemoryRouter>
      <ApiStatus />
    </MemoryRouter>,
  )
}

it('shows online when the health endpoint answers', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ ok: true, loaded: [] }) }))
  renderPill()
  expect(await screen.findByText('Model online')).toBeInTheDocument()
  expect(screen.getByTestId('api-status')).toHaveAttribute('data-state', 'online')
})

it('shows offline when the server cannot be reached', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed to fetch')))
  renderPill()
  expect(await screen.findByText('Model offline')).toBeInTheDocument()
  expect(screen.getByTestId('api-status')).toHaveAttribute('data-state', 'offline')
})
