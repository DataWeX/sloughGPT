import { _getToken, _log } from './ports'
import { consumeSSEChunk, consumeSSEDrain } from './sse-parse'
import { _corrId, _trackCorrId } from './corr-id'
import { _resolveUrl } from './url'

/**
 * Set once the document has started tearing down (navigating away or closing).
 * `beforeunload` fires before Firefox rejects the in-flight fetch with a
 * `NetworkError`, and at that instant `document.visibilityState` can still
 * read `visible`; `pagehide` covers the tab-close case. A bfcache restore puts
 * the document back in use.
 */
let pageTeardownStarted = false
if (typeof window !== 'undefined') {
  const markTeardown = () => {
    pageTeardownStarted = true
  }
  // `beforeunload` is the signal that precedes the fetch rejection (Firefox
  // rejects the in-flight request before `pagehide`); `pagehide` covers tab
  // close, where the rejection can arrive first. A cancelled navigation
  // leaves the flag set until the window regains focus, so reset it there.
  window.addEventListener('beforeunload', markTeardown)
  window.addEventListener('pagehide', markTeardown)
  window.addEventListener('focus', () => {
    pageTeardownStarted = false
  })
  window.addEventListener('pageshow', (event) => {
    if (event.persisted) pageTeardownStarted = false
  })
}

/**
 * A failed fetch/read is either the caller aborting or the page being torn
 * down — neither is a failed request. Aborts are explicit: the signal is
 * aborted or the rejection is an `AbortError`. A navigation is not: Firefox
 * rejects the in-flight fetch with `NetworkError when attempting to fetch
 * resource.` while the caller's signal is still unaborted (the page is
 * unloading, so nothing got the chance to abort it). Teardown is recognised
 * by the pagehide/beforeunload flag, or by a hidden document for the cases
 * where the page was backgrounded before the connection dropped. The same
 * error on a live, visible page is a genuine failure and keeps logging at
 * error level.
 */
function isAbortOrTeardown(e: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted === true) return true
  if (e instanceof Error && e.name === 'AbortError') return true
  if (!(e instanceof Error) || !e.message.includes('NetworkError')) return false
  return (
    pageTeardownStarted ||
    (typeof document !== 'undefined' && document.visibilityState === 'hidden')
  )
}

export interface SSEEvent {
  stream?: string
  phase?: string
  status?: string
  data?: Record<string, unknown>
  meta?: Record<string, unknown>
  message?: string
  error?: string
  id?: string
}

interface StreamSSEOptions {
  method?: string
  body?: unknown
  signal?: AbortSignal
  noAuth?: boolean
  lastEventId?: string
  maxRetries?: number
}

export interface SSEFetchOptions {
  /** Defaults to GET — a subscription, matching what createSSEStream always did. */
  method?: string
  /** Merged OVER the defaults (Content-Type / auth / Last-Event-ID). */
  headers?: Record<string, string>
  body?: unknown
  signal?: AbortSignal
  noAuth?: boolean
  lastEventId?: string
}

/**
 * The single SSE wire fetch: resolves the base URL (public API URL, preserving
 * the same-origin `/api/planner|calendar` exception), attaches the bearer token
 * and correlation id, and hands the raw Response back.
 *
 * BOTH stream control flows use it — `streamSSE` layers retry + envelope
 * semantics on top, `createSSEStream` layers callbacks + reconnect — so base
 * URL and auth are decided exactly once instead of twice.
 *
 * Deliberately performs no logging: it is on both hot paths, and the app's
 * logger belongs to the transport's caller, not the wire.
 */
export async function fetchSSE(url: string, opts: SSEFetchOptions = {}): Promise<Response> {
  const method = opts.method ?? 'GET'
  const headers: Record<string, string> = {}
  if (method !== 'GET') headers['Content-Type'] = 'application/json'
  if (!opts.noAuth) {
    const token = _getToken()
    if (token) headers['Authorization'] = `Bearer ${token}`
  }
  if (opts.lastEventId) headers['Last-Event-ID'] = opts.lastEventId
  if (opts.headers) Object.assign(headers, opts.headers)

  return fetch(_resolveUrl(url), {
    method,
    headers,
    body: opts.body != null ? JSON.stringify(opts.body) : undefined,
    signal: opts.signal,
  })
}

export async function* streamSSE(url: string, opts?: StreamSSEOptions): AsyncGenerator<SSEEvent> {
  const method = opts?.method ?? 'POST'
  const maxRetries = opts?.maxRetries ?? 3
  const baseDelay = 500

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const corrId = _corrId()

    _trackCorrId(corrId, url)

    _log().debug(`>>> SSE ${method} ${url} corr=${corrId}`, { corrId, method, url })

    let res: Response
    try {
      // fetchSSE owns base URL + auth + Content-Type; we only add our corr id.
      res = await fetchSSE(url, {
        method,
        body: opts?.body,
        signal: opts?.signal,
        noAuth: opts?.noAuth,
        lastEventId: opts?.lastEventId,
        headers: { 'X-Correlation-ID': corrId },
      })
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Network error'
      if (isAbortOrTeardown(e, opts?.signal)) {
        _log().debug(`<<< SSE ${method} ${url} aborted corr=${corrId}`, { corrId, reason: msg })
      } else {
        _log().error(`<<< SSE ${method} ${url} FAILED corr=${corrId}: ${msg}`, { corrId })
      }
      yield { status: 'error', message: `Connection error: ${msg}` }
      return
    }

    _log().debug(`<<< SSE ${method} ${url} ${res.status} corr=${corrId}`, {
      corrId,
      status: res.status,
    })

    if (!res.ok) {
      const status = res.status
      if (status === 503 && attempt < maxRetries) {
        const delay = baseDelay * Math.pow(2, attempt)
        _log().warning(
          `SSE retry ${attempt + 1}/${maxRetries} ${method} ${url} ${status} delay=${delay}ms corr=${corrId}`,
          { corrId, method, url, status, attempt, maxRetries, delay },
        )
        await new Promise((r) => setTimeout(r, delay))
        continue
      }
      yield {
        status: 'error',
        message: `HTTP ${res.status}${res.statusText ? `: ${res.statusText}` : ''}`,
        data: { http_status: res.status, error: `HTTP ${res.status}` },
      }
      return
    }

    if (!res.body) {
      yield { status: 'error', message: 'No response body' }
      return
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    try {
      while (true) {
        let chunk: ReadableStreamReadResult<Uint8Array>
        try {
          chunk = await reader.read()
        } catch (e) {
          if (isAbortOrTeardown(e, opts?.signal)) {
            yield { status: 'error', message: 'Stream aborted' }
            return
          }
          const msg = e instanceof Error ? e.message : 'Read error'
          yield { status: 'error', message: `Stream disconnected: ${msg}` }
          return
        }
        if (chunk.done) break
        const { events, buffer: nextBuffer } = consumeSSEChunk(
          buffer,
          decoder,
          chunk.value,
          (payload) =>
            _log().warning('SSE malformed JSON payload skipped', {
              payload,
              exception: 'parse error',
            }),
        )
        buffer = nextBuffer
        for (const event of events) {
          yield event as SSEEvent
        }
      }
      // Drain remaining partial buffer
      const drained = consumeSSEDrain(buffer)
      for (const event of drained) {
        yield event as SSEEvent
      }
      return
    } finally {
      reader.releaseLock()
    }
  }
}
