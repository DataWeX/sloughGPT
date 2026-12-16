/**
 * Agent Loop approval journey (ux/agents "Watch the Factory", journey
 * 13-agents-loop approval leg).
 *
 * The loop stream is stubbed at the fetch seam with a manually driven
 * ReadableStream: the server side of the real contract (PLAN → parked
 * APPROVAL_REQUESTED → settle via POST /agents/loop/approve →
 * TOOL_RESULT → FINAL) plays out at test speed, so the parked banner can
 * be asserted and clicked mid-run — impossible with a static intercept
 * body, which would blast every frame through before the click.
 *
 * Non-loop requests delegate to the original fetch, so the standard
 * cy.intercept API mocks (mockHealth/mockAgents) still apply.
 */

interface StubWindow extends Window {
  __loopApproveBody?: { run_id?: string; approved?: boolean }
}

function frame(obj: Record<string, unknown>): string {
  return `data: ${JSON.stringify(obj)}\n\n`
}

function installLoopStub(win: Window) {
  const stubWin = win as StubWindow
  const origFetch = win.fetch.bind(win)
  const encoder = new win.TextEncoder()
  let controller: ReadableStreamDefaultController<Uint8Array> | null = null

  const send = (obj: Record<string, unknown>) => {
    controller?.enqueue(encoder.encode(frame(obj)))
  }

  win.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url =
      typeof input === 'string' ? input : input instanceof win.Request ? input.url : String(input)

    if (url.includes('/agents/loop/approve')) {
      const body = JSON.parse(String(init?.body ?? '{}'))
      stubWin.__loopApproveBody = body
      const approved = body.approved === true
      // The parked call settles; the stream resumes and finishes.
      setTimeout(() => {
        if (approved) {
          send({
            phase: 'TOOL_RESULT',
            data: { name: 'run_code', success: true, output: 'pip check: no broken requirements' },
          })
          send({ phase: 'FINAL', data: { text: 'Upgrade check passed.' } })
        } else {
          send({
            phase: 'TOOL_RESULT',
            data: { name: 'run_code', success: false, error: 'denied by operator' },
          })
          send({ phase: 'FINAL', data: { text: 'Stopped: code execution was denied.' } })
        }
        controller?.close()
        controller = null
      }, 50)
      return new win.Response(
        JSON.stringify({
          success: true,
          data: { run_id: body.run_id, approved: body.approved, resolved: true },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }

    if (url.includes('/agents/loop')) {
      const stream = new win.ReadableStream<Uint8Array>({
        start(c) {
          controller = c
        },
      })
      queueMicrotask(() => {
        send({
          phase: 'PLAN',
          data: { run_id: 'stub-run-1', tools: ['web_search', 'run_code'] },
        })
        send({
          phase: 'APPROVAL_REQUESTED',
          data: {
            name: 'run_code',
            args: { language: 'python', code: 'python -m pip check' },
          },
        })
      })
      return new win.Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }

    return origFetch(input, init)
  }
}

function visitAgentsWithLoopStub() {
  cy.mockHealth()
  cy.mockAgents()
  cy.visit('/agents', { onBeforeLoad: installLoopStub })
  cy.contains('Agent Loop', { timeout: 20000 }).should('exist')
  cy.get('body').then(($body) => {
    if ($body.text().includes('Continue anyway')) {
      cy.contains('Continue anyway').click()
      cy.wait(400)
    }
  })
  cy.get('#agent-loop-task').type('Run the upgrade check')
  cy.contains('button', 'Run agent').click()
}

describe('Agent Loop — interactive approval journey', () => {
  it('parks on run_code, Approve settles it, and the run completes', () => {
    visitAgentsWithLoopStub()

    // Parked: the shared approval banner is up, the run is paused.
    cy.contains('Waiting for your approval', { timeout: 10000 }).should('exist')
    cy.contains('run_code').should('exist')
    cy.contains('button', 'Approve').should('not.be.disabled')

    cy.contains('button', 'Approve').click()

    // The click settled the server-side decision for the stub run id.
    cy.window().should((win) => {
      expect((win as StubWindow).__loopApproveBody).to.deep.include({
        run_id: 'stub-run-1',
        approved: true,
      })
    })

    // Stream resumes and completes; the result lands in the panel.
    cy.contains('Upgrade check passed.', { timeout: 10000 }).should('exist')
    cy.contains('Waiting for your approval').should('not.exist')
  })

  it('Deny settles with false and the run reports the denial', () => {
    visitAgentsWithLoopStub()

    cy.contains('Waiting for your approval', { timeout: 10000 }).should('exist')
    cy.contains('button', 'Deny').click()

    cy.window().should((win) => {
      expect((win as StubWindow).__loopApproveBody).to.deep.include({
        run_id: 'stub-run-1',
        approved: false,
      })
    })

    cy.contains('Stopped: code execution was denied.', { timeout: 10000 }).should('exist')
  })
})
