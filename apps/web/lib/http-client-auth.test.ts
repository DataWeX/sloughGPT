import { beforeEach, describe, expect, it, vi } from 'vitest'
import { _globalInterceptors } from '../../lib/state'
import { useAuthStore } from './auth'

// Mock notify so we can assert the toast is shown on 401
vi.mock('./notify', () => ({
  notify: { toast: vi.fn(), banner: vi.fn(), dismissBanner: vi.fn(), clearToasts: vi.fn(), dismissToast: vi.fn(), process: vi.fn() },
}))

import { notify } from './notify'

describe('401 auth interceptor', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    // Reset the global response interceptors so we start clean each test
    _globalInterceptors.response.clear()
    useAuthStore.setState({
      user: { id: '1', username: 'alice', email: 'a@b.com', role: 'user', status: 'active', tenant_id: 't1' },
      token: 'valid-token',
      isAuthenticated: true,
      workspaces: [],
      currentWorkspace: null,
    })
  })

  it('clears token and shows toast on 401 envelope', async () => {
    // Register the interceptor (same as http-client.ts does at module load)
    _globalInterceptors.response.use((envelope) => {
      if (envelope.status === 401) {
        useAuthStore.getState().logout()
        notify.toast('Session expired — please log in again', { type: 'error' })
      }
      return envelope
    })

    const envelope = {
      ok: false,
      status: 401,
      statusText: 'Unauthorized',
      headers: new Headers(),
      text: JSON.stringify({ error: true, code: 'E_AUTH_MISSING', message: 'Missing or invalid Authorization header' }),
      config: {
        method: 'GET',
        url: '/v1/models',
        fullUrl: 'http://localhost:8080/v1/models',
        headers: { authorization: 'Bearer stale-token' },
        correlationId: 'test-corr-id',
        startTime: Date.now(),
        opts: {},
      },
    }

    const result = await _globalInterceptors.response.run(envelope)

    // Envelope passed through unchanged
    expect(result.status).toBe(401)
    expect(result.ok).toBe(false)

    // Token cleared
    const state = useAuthStore.getState()
    expect(state.token).toBeNull()
    expect(state.isAuthenticated).toBe(false)
    expect(state.user).toBeNull()

    // Toast shown
    expect(notify.toast).toHaveBeenCalledWith('Session expired — please log in again', { type: 'error' })
  })

  it('non-401 envelope passes through untouched', async () => {
    _globalInterceptors.response.use((envelope) => {
      if (envelope.status === 401) {
        useAuthStore.getState().logout()
        notify.toast('Session expired — please log in again', { type: 'error' })
      }
      return envelope
    })

    const envelope = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers(),
      text: '{"data":{}}',
      config: {
        method: 'GET',
        url: '/health',
        fullUrl: 'http://localhost:8080/health',
        headers: {},
        correlationId: 'test-corr-id',
        startTime: Date.now(),
        opts: {},
      },
    }

    const result = await _globalInterceptors.response.run(envelope)

    expect(result.status).toBe(200)
    expect(result.ok).toBe(true)

    // Token NOT cleared
    const state = useAuthStore.getState()
    expect(state.token).toBe('valid-token')
    expect(state.isAuthenticated).toBe(true)

    // No toast
    expect(notify.toast).not.toHaveBeenCalled()
  })
})
