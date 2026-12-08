import { resolveApiBase } from '@/lib/apiBase'

export type Mode = 'pretrain' | 'sft'
export type Task = 'punctuation' | 'typos' | 'spacing' | 'combined' | 'identity'

export interface GenerateRequest {
  mode: Mode
  prompt?: string
  task?: Task
  input?: string
  max_new_tokens: number
  temperature: number
  top_k: number
}

export interface GenerateResult {
  mode: Mode
  completion: string
  guarded?: boolean
  new_tokens: number
  seconds: number
  tokens_per_sec: number | null
  device: string
  step: number | null
}

export interface Health {
  ok: boolean
  loaded: Mode[]
  local_weights?: Partial<Record<Mode, boolean>>
}

export const MAX_INPUT_CHARS = 800

/** Resolves to the health payload, or null when the API is not reachable (static hosting). */
export async function fetchHealth(signal?: AbortSignal): Promise<Health | null> {
  try {
    const base = await resolveApiBase({ signal })
    if (base === null) return null
    const response = await fetch(`${base}/api/health`, { signal })
    if (!response.ok) return null
    const data = (await response.json()) as Health
    return data.ok === true ? data : null
  } catch (error) {
    if (signal?.aborted) throw error
    return null
  }
}

export async function requestGeneration(
  body: GenerateRequest,
  signal?: AbortSignal,
): Promise<GenerateResult> {
  const base = await resolveApiBase({ force: true, signal })
  if (base === null) throw new Error('The model server is offline.')
  const response = await fetch(`${base}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  let data: unknown = null
  try {
    data = await response.json()
  } catch {
    // non-JSON body: fall through to the generic message below
  }
  if (!response.ok) {
    const message = (data as { error?: string } | null)?.error
    throw new Error(message ?? `Request failed (${response.status})`)
  }
  return data as GenerateResult
}
