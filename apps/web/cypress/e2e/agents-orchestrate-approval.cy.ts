/**
 * Multi-Agent Orchestration approval journey (ux/agents, journey
 * 13-agents-loop orchestrate leg).
 *
 * Mirror of agents-loop-approval.cy.ts for the orchestrate stream: the
 * server side of the real contract (PLAN with approval_run_id + tasks →
 * parked APPROVAL_REQUESTED → settle via POST /agents/orchestrate/approve →
 * EXECUTE/COMPOSE → complete) plays out over a manually driven
 * ReadableStream at fetch-stub speed, so the shared parked banner can be
 * asserted and clicked mid-run. Non-orchestrate requests delegate to the
 * original fetch, keeping the cy.intercept API mocks in effect.
 */

interface StubWindow extends Window {
  __orchApproveBody?: { run_id?: string; approved?: boolean }
}

function frame(obj: Record<string, unknown>): string {
  return `data: ${JSON.stringify(obj)}\n\n`
}

const TASKS = [
  { id: 't1', agent: 'Coder', description: 'Benchmark attention kernels', depends_on: [] },
  { id: 't2', agent: 'Writer', description: 'Write the summary', depends_on: ['t1'] },
]

function installOrchestrateStub(win: Window) {
  const stubWin = win as StubWindow
  const origFetch = win.fetch.bind(win)
  const encoder = new win.TextEncoder()
  let controller: ReadableStreamDefaultController<Uint8Array> | null = null

  const send = (obj: Record<string, unknown>) => {
    controller?.enqueue(encoder.encode(frame(obj)))
  }

  const finishApproved = () => {
    send({
      phase: 'EXECUTE',
      status: 'success',
      data: { task_id: 't1', status: 'completed', agent: 'Coder' },
    })
    send({ phase: 'COMPOSE', status: 'working', data: {} })
    send({
      phase: 'COMPOSE',
      status: 'complete',
      data: { response: 'Benchmark done: kernels measured, summary written.', tasks: TASKS },
    })
  }

  const finishDenied = () => {
    send({
      phase: 'EXECUTE',
      status: 'error',
      data: { task_id: 't1', status: 'failed', agent: 'Coder', error: 'denied by operator' },
    })
    send({
      phase: 'COMPOSE',
      status: 'complete',
      data: { response: 'Stopped: code execution was denied.', tasks: TASKS },
    })
  }

  win.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url =
      typeof input === 'string' ? input : input instanceof win.Request ? input.url : String(input)

    if (url.includes('/agents/runs')) {
      // onComplete (and mount) refetch run history — keep the SPA fallback
      // HTML out of the JSON parser.
      return new win.Response(JSON.stringify({ runs: [], count: 0 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }

    if (url.includes('/agents/orchestrate/approve')) {
      const body = JSON.parse(String(init?.body ?? '{}'))
      stubWin.__orchApproveBody = body
      setTimeout(() => {
        if (body.approved === true) finishApproved()
        else finishDenied()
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

    if (url.includes('/agents/orchestrate')) {
      const stream = new win.ReadableStream<Uint8Array>({
        start(c) {
          controller = c
        },
      })
      queueMicrotask(() => {
        send({
          stream: 'agent',
          phase: 'PLAN',
          status: 'success',
          data: { approval_run_id: 'orch-stub-1', tasks: TASKS },
        })
        send({
          stream: 'agent',
          phase: 'APPROVAL_REQUESTED',
          status: 'working',
          data: {
            name: 'run_code',
            args: { language: 'python', code: 'benchmark_kernels()' },
            run_id: 'orch-stub-1',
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

function visitAgentsWithOrchestrateStub() {
  cy.mockHealth()
  cy.mockAgents()
  // onComplete refetches run history; without this the SPA fallback HTML
  // reaches the JSON parser and surfaces as an unhandled rejection.
  cy.intercept('GET', '/agents/runs*', { statusCode: 200, body: { runs: [], count: 0 } })
  cy.visit('/agents', { onBeforeLoad: installOrchestrateStub })
  cy.contains('Multi-Agent Orchestration', { timeout: 20000 }).should('exist')
  cy.get('body').then(($body) => {
    if ($body.text().includes('Continue anyway')) {
      cy.contains('Continue anyway').click()
      cy.wait(400)
    }
  })
  cy.get('#orch-goal').type('Benchmark the attention kernels and summarize')
  cy.contains('button', 'Orchestrate').click()
}

describe('Orchestration — interactive approval journey', () => {
  it('plans tasks, parks on run_code, Approve settles it, and the run completes', () => {
    visitAgentsWithOrchestrateStub()

    // PLAN consumed: stations render before the decision.
    cy.contains('Benchmark attention kernels', { timeout: 10000 }).should('exist')
    cy.contains('Write the summary').should('exist')

    // Parked: the shared approval banner is up, the run is paused.
    cy.contains('Waiting for your approval', { timeout: 10000 }).should('exist')
    cy.contains('run_code').should('exist')
    cy.contains('button', 'Approve').should('not.be.disabled')

    cy.contains('button', 'Approve').click()

    cy.window().should((win) => {
      expect((win as StubWindow).__orchApproveBody).to.deep.include({
        run_id: 'orch-stub-1',
        approved: true,
      })
    })

    // Stream resumes and completes; the composed response lands in Result.
    cy.contains('Benchmark done: kernels measured, summary written.', {
      timeout: 10000,
    }).should('exist')
    cy.contains('Waiting for your approval').should('not.exist')
  })

  it('Deny settles with false and the run reports the denial', () => {
    visitAgentsWithOrchestrateStub()

    cy.contains('Waiting for your approval', { timeout: 10000 }).should('exist')
    cy.contains('button', 'Deny').click()

    cy.window().should((win) => {
      expect((win as StubWindow).__orchApproveBody).to.deep.include({
        run_id: 'orch-stub-1',
        approved: false,
      })
    })

    cy.contains('Stopped: code execution was denied.', { timeout: 10000 }).should('exist')
  })
})
