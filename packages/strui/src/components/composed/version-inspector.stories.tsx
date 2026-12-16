import type { Meta, StoryObj } from '@storybook/react'

import { FEATURE_VERSIONS, STRUI_VERSION, type VersionTransition } from '../../versions'
import { VersionInspector } from './version-inspector'

// Mirrors the backend FEATURE_VERSIONS payload from GET /health/detailed
// (apps/api/server/version.py version_info()), with one deliberate
// mismatch (chat) and one omitted feature (benchmark) so the aligned,
// mismatched and unknown states are all visible in one view.
const backendFeatures = Object.fromEntries(
  Object.entries(FEATURE_VERSIONS)
    .filter(([name]) => name !== 'benchmark')
    .map(([name, info]) => [
      name,
      {
        backend: info.backend,
        api: name === 'chat' ? '9.9.9' : info.api,
        state: info.state,
      },
    ]),
)

// Oldest→newest, as read_version_history() returns them; the inspector
// displays newest first.
const transitions: VersionTransition[] = [
  {
    at: '2026-12-16T00:00:00+00:00',
    feature: 'core',
    kind: 'register',
    from: null,
    to: { api: '1.0.0', state: 'stable' },
    source: 'manual',
    reason: 'Initial registration: version-state ledger introduced',
  },
  {
    at: '2026-12-18T00:00:00+00:00',
    feature: 'chat',
    kind: 'state',
    from: { api: '1.0.0', state: 'stable' },
    to: { api: '1.0.0', state: 'beta' },
    source: 'manual',
    reason: 'Streaming changes under test',
  },
  {
    at: '2026-12-20T00:00:00+00:00',
    feature: 'chat',
    kind: 'version+state',
    from: { api: '1.0.0', state: 'beta' },
    to: { api: '1.1.0', state: 'stable' },
    source: 'manual',
  },
]

const meta = {
  title: 'Composed/VersionInspector',
  component: VersionInspector,
  tags: ['autodocs'],
  parameters: {
    docs: {
      description: {
        component:
          'Feature version ↔ backend alignment, lifecycle states, and recent ' +
          'entries from config/version_history.jsonl.',
      },
    },
  },
} satisfies Meta<typeof VersionInspector>

export default meta

type Story = StoryObj<typeof VersionInspector>

/** Registry only — what renders before /health/detailed responds. */
export const Default: Story = {
  render: () => (
    <div className="str-safe-x max-w-xl p-4">
      <VersionInspector />
    </div>
  ),
}

/** Backend alignment: matched, mismatched (chat) and unknown (benchmark, icons). */
export const WithBackendAlignment: Story = {
  render: () => (
    <div className="str-safe-x max-w-xl p-4">
      <VersionInspector backendFeatures={backendFeatures} />
    </div>
  ),
}

/** Recent ledger transitions, newest first. */
export const WithTransitions: Story = {
  render: () => (
    <div className="str-safe-x max-w-xl p-4">
      <VersionInspector backendFeatures={backendFeatures} transitions={transitions} />
    </div>
  ),
}

/** Framed as on Settings → System, where this component ships in the app. */
export const InSettingsCard: Story = {
  render: () => (
    <div className="str-safe-x max-w-xl p-4">
      <div className="rounded-lg border border-border bg-card">
        <div className="p-4 pb-2">
          <p className="text-base font-semibold">Version inspector</p>
          <p className="text-sm text-muted-foreground">
            Strui component ↔ backend feature version alignment
          </p>
        </div>
        <div className="p-4 pt-0">
          <VersionInspector backendFeatures={backendFeatures} transitions={transitions} />
          <div className="mt-3 flex items-center justify-between border-t border-border/40 pt-3">
            <p className="text-xs text-muted-foreground">Component ↔ feature version sync</p>
            <span className="font-mono text-xs text-muted-foreground">strui {STRUI_VERSION}</span>
          </div>
        </div>
      </div>
    </div>
  ),
}
