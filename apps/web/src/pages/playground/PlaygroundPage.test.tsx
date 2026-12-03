import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import PlaygroundPage from './PlaygroundPage'

const result = {
  mode: 'pretrain',
  completion: ' the capital',
  new_tokens: 2,
  seconds: 0.5,
  tokens_per_sec: 4,
  device: 'cpu',
  step: 7,
}

function mockApi(online: boolean) {
  const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
    if (!online) throw new TypeError('Failed to fetch')
    if (url === '/api/health') return Response.json({ ok: true, loaded: [], local_weights: { sft: true } })
    return Response.json(result)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => vi.unstubAllGlobals())

describe('PlaygroundPage', () => {
  it('shows the offline state with the start command', async () => {
    mockApi(false)
    render(<PlaygroundPage />)
    expect(await screen.findByText('Model offline')).toBeInTheDocument()
    expect(screen.getByText(/uv run python scripts\/serve_frontend.py/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /generate/i })).toBeDisabled()
  })

  it('generates and shows stats', async () => {
    const fetchMock = mockApi(true)
    render(<PlaygroundPage />)
    const button = screen.getByRole('button', { name: /generate/i })
    await waitFor(() => expect(button).toBeEnabled())
    await userEvent.click(button)
    expect(await screen.findByText('the capital')).toBeInTheDocument()
    expect(screen.getByText('4.0 tok/s')).toBeInTheDocument()
    const body = JSON.parse(String(fetchMock.mock.calls.at(-1)?.[1]?.body))
    expect(body).toMatchObject({ mode: 'pretrain', max_new_tokens: 24 })
  })

  it('switches to editor mode', async () => {
    mockApi(true)
    render(<PlaygroundPage />)
    await userEvent.click(screen.getByRole('tab', { name: 'Editor (SFT)' }))
    expect(screen.getByLabelText('Text to edit')).toBeInTheDocument()
    expect(screen.getByText(/Instruction:/)).toBeInTheDocument()
  })
})
