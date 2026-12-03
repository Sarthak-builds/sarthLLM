import { afterEach, describe, expect, it, vi } from 'vitest'
import { clearApiBaseCache, parseRegistry, resolveApiBase } from './apiBase'

afterEach(() => {
  vi.unstubAllGlobals()
  clearApiBaseCache()
})

describe('parseRegistry', () => {
  it('accepts an https URL and keeps only its origin', () => {
    expect(parseRegistry({ url: 'https://abc.trycloudflare.com/some/path' })).toBe('https://abc.trycloudflare.com')
  })
  it.each([
    [null],
    [{}],
    [{ url: null }],
    [{ url: 'http://abc.trycloudflare.com' }],
    [{ url: 'not a url' }],
    [{ url: 42 }],
  ])('rejects %j', (value) => {
    expect(parseRegistry(value)).toBeNull()
  })
})

describe('resolveApiBase', () => {
  it('is same-origin on localhost without touching the network', async () => {
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
    expect(await resolveApiBase()).toBe('')
    expect(fetchMock).not.toHaveBeenCalled()
  })
})
