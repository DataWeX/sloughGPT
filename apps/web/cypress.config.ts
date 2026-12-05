import { writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { defineConfig } from 'cypress'

/**
 * E2E tests mock the API same-origin (card 20261123_135845): the client sends
 * root-relative requests, so intercepts default to a '' base
 * (cypress/support/api-base.ts). Point at a real backend with
 * `cypress run --env apiUrl=http://127.0.0.1:8001` when needed.
 * Run: `npm run e2e:vite` or start `npm run dev` and `npm run e2e`.
 */

// Directory the hydration dump is written into. Removed by 20ddfd7fc when
// loadEnv() went away (it had defined envDir), but the writeHydrationDump
// task below still referenced it — leaving every zz-hydration-diag run to die
// with "envDir is not defined" (card 20261125_130530). .hydration-dump.json
// is gitignored in apps/web/.gitignore, so __dirname (= apps/web) is the
// destination the task was written for.
const envDir = typeof __dirname !== 'undefined' ? __dirname : process.cwd()

export default defineConfig({
  e2e: {
    baseUrl: 'http://localhost:5173',
    // Specs that are DESIGNED to fail live in cypress/e2e/gate/ and are run
    // only by the dedicated CI gate, which asserts exit != 0 (card
    // 20261125_130530). NOTE: this exclusion filters an explicit `--spec`
    // too — pointing `--spec` at an excluded spec yields "no spec files were
    // found" + exit 1, which an inverted gate would misread as success. That
    // is why the gate has its own config (cypress.gate.config.ts) instead of
    // a `--spec` override.
    //
    // QUARANTINED 2026-12-05 (card 20261205_073916): the two capture specs
    // assert nothing about behaviour (0 and 1 assertions in 50 tests) and only
    // call cy.screenshot*/cy.viewport(). While Cypress drives those captures
    // the app intermittently throws "Cannot commit the same tree as before"
    // (React 19.3 completeRoot) or "You cannot render a <Router> inside
    // another <Router>", reding the whole E2E job on ~3 of every 5 full runs
    // since 2026-12-04 (PR #463 x3, PR #451, run 47350396767) with no PR
    // content involved. Files untouched; the specs are excluded, not deleted.
    // RESTORE when the React pin/double-mount guard lands (apps/web/
    // vite-entry.tsx renders createRoot at module scope) and the specs pass
    // two consecutive full runs, or when they retire with the journey-harness
    // port (card 20261123_073054).
    excludeSpecPattern: [
      '**/gate/**',
      '**/visual-headers.cy.ts',
      '**/visual-interactions.cy.ts',
    ],
    video: false,
    screenshotOnRunFailure: true,
    defaultCommandTimeout: 15_000,
    pageLoadTimeout: 120000,
    experimentalMemoryManagement: true,
    numTestsKeptInMemory: 1,
    setupNodeEvents(on) {
      // zz-hydration-diag.cy.ts dumps post-hydration head/body for debugging.
      on('task', {
        writeHydrationDump(contents: string) {
          writeFileSync(join(envDir, '.hydration-dump.json'), contents)
          return null
        },
      })
    },
  },
})
