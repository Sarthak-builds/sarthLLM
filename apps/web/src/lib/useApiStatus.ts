import { useCallback, useEffect, useState } from 'react'
import { fetchHealth, type Health } from '@/pages/playground/api'

export type ApiState = 'checking' | 'online' | 'offline'

const POLL_MS = 20_000

/** Polls the model API so any page can show whether it is reachable right now. */
export function useApiStatus() {
  const [state, setState] = useState<ApiState>('checking')
  const [health, setHealth] = useState<Health | null>(null)

  const check = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await fetchHealth(signal)
      setHealth(data)
      setState(data ? 'online' : 'offline')
    } catch {
      // aborted on unmount
    }
  }, [])

  useEffect(() => {
    const abort = new AbortController()
    void check(abort.signal)
    const timer = window.setInterval(() => void check(abort.signal), POLL_MS)
    const onVisible = () => {
      if (document.visibilityState === 'visible') void check(abort.signal)
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      abort.abort()
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [check])

  return { state, health, recheck: () => check() }
}
