/**
 * Where the model API lives.
 *
 * - Local dev, Docker, `serve_frontend.py`: same origin, so the base is ''.
 * - A build with VITE_API_BASE set: that fixed URL.
 * - The hosted site: the maintainer's PC runs the model behind a Cloudflare quick tunnel whose address
 *   changes each session, so `scripts/go_live.py` publishes it to a small JSON file on the Hugging Face
 *   Space and this module reads it at runtime. `url: null` (or an unreachable file) means offline.
 */
export const REGISTRY_URL = 'https://huggingface.co/spaces/Sarthakhq/sarthllm/raw/main/api.json'

const FIXED_BASE: string = (import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '')
const TTL_MS = 20_000

export interface Registry {
  url: string | null
  updated?: string
}

function isLocalHost(hostname: string): boolean {
  return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]' || hostname === ''
}

/** Accepts only an https URL on trycloudflare.com or a plain origin the registry owner controls. */
export function parseRegistry(data: unknown): string | null {
  if (!data || typeof data !== 'object') return null
  const url = (data as Registry).url
  if (typeof url !== 'string') return null
  try {
    const parsed = new URL(url)
    if (parsed.protocol !== 'https:') return null
    return parsed.origin
  } catch {
    return null
  }
}

let cached: { at: number; base: string | null } | null = null

/** Returns the API base ('' for same origin), or null when no server is published. */
export async function resolveApiBase(options: { force?: boolean; signal?: AbortSignal } = {}): Promise<string | null> {
  if (FIXED_BASE) return FIXED_BASE
  if (typeof window === 'undefined' || isLocalHost(window.location.hostname)) return ''
  const now = Date.now()
  if (!options.force && cached && now - cached.at < TTL_MS) return cached.base
  let base: string | null = null
  try {
    const response = await fetch(`${REGISTRY_URL}?t=${now}`, { cache: 'no-store', signal: options.signal })
    if (response.ok) base = parseRegistry(await response.json())
  } catch (error) {
    if (options.signal?.aborted) throw error
  }
  cached = { at: now, base }
  return base
}

export function clearApiBaseCache() {
  cached = null
}
