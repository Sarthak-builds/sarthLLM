import { useCallback, useEffect, useState } from 'react'

const PREFIX = '#step-'

function readHash(ids: string[]) {
  const h = typeof window === 'undefined' ? '' : window.location.hash
  const id = h.startsWith(PREFIX) ? h.slice(PREFIX.length) : ''
  return ids.includes(id) ? id : ids[0]
}

/** Selected step id kept in sync with the URL hash (#step-<id>) so every step is linkable. */
export function useStepSelection(ids: string[]) {
  const [selectedId, setSelectedId] = useState(() => readHash(ids))

  useEffect(() => {
    const onHash = () => setSelectedId(readHash(ids))
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [ids])

  const select = useCallback(
    (id: string) => {
      if (!ids.includes(id)) return
      setSelectedId(id)
      const url = `${window.location.pathname}${window.location.search}${PREFIX}${id}`
      window.history.replaceState(window.history.state, '', url)
    },
    [ids],
  )

  return [selectedId, select] as const
}
