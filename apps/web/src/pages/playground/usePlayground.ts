import { useCallback, useEffect, useRef, useState } from 'react'
import {
  fetchHealth,
  requestGeneration,
  type GenerateRequest,
  type GenerateResult,
  type Health,
} from './api'

export type ApiStatus = 'checking' | 'online' | 'offline'

export function usePlayground() {
  const [status, setStatus] = useState<ApiStatus>('checking')
  const [health, setHealth] = useState<Health | null>(null)
  const [result, setResult] = useState<GenerateResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const controller = useRef<AbortController | null>(null)

  const check = useCallback(async (signal?: AbortSignal) => {
    setStatus('checking')
    try {
      const data = await fetchHealth(signal)
      setHealth(data)
      setStatus(data ? 'online' : 'offline')
    } catch {
      // aborted on unmount; nothing to update
    }
  }, [])

  useEffect(() => {
    const abort = new AbortController()
    void check(abort.signal)
    return () => {
      abort.abort()
      controller.current?.abort()
    }
  }, [check])

  const generate = useCallback(async (request: GenerateRequest) => {
    controller.current?.abort()
    const abort = new AbortController()
    controller.current = abort
    setLoading(true)
    setError(null)
    try {
      const data = await requestGeneration(request, abort.signal)
      if (abort.signal.aborted) return
      setResult(data)
      setStatus('online')
      setHealth((current) =>
        current && !current.loaded.includes(data.mode)
          ? { ...current, loaded: [...current.loaded, data.mode] }
          : current,
      )
    } catch (caught) {
      if (abort.signal.aborted) return
      if (caught instanceof TypeError) {
        setStatus('offline')
      } else {
        setError(caught instanceof Error ? caught.message : 'Something went wrong')
      }
    } finally {
      if (controller.current === abort) {
        controller.current = null
        setLoading(false)
      }
    }
  }, [])

  const cancel = useCallback(() => {
    controller.current?.abort()
    controller.current = null
    setLoading(false)
  }, [])

  const reset = useCallback(() => {
    setResult(null)
    setError(null)
  }, [])

  return { reset, status, health, result, error, loading, generate, cancel, recheck: () => check() }
}
