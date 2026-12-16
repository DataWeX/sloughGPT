import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import type { VersionTransition } from '../../versions'
import { VersionInspector } from './version-inspector'

const TRANSITIONS: VersionTransition[] = [
  {
    at: '2026-12-16T00:00:00+00:00',
    feature: 'core',
    kind: 'register',
    from: null,
    to: { api: '1.0.0', state: 'stable' },
    source: 'manual',
    reason: 'Initial registration',
  },
  {
    at: '2026-12-20T00:00:00+00:00',
    feature: 'chat',
    kind: 'version',
    from: { api: '1.0.0', state: 'stable' },
    to: { api: '1.1.0', state: 'stable' },
    source: 'manual',
  },
]

describe('VersionInspector', () => {
  it('renders lifecycle state badges as visible text', () => {
    const html = renderToStaticMarkup(<VersionInspector />)
    expect(html).toContain('core')
    expect(html).toContain('stable')
  })

  it('summarizes feature count and states', () => {
    const html = renderToStaticMarkup(<VersionInspector />)
    expect(html).toContain('features')
    expect(html).toContain('stable 21')
  })

  it('reports alignment counts as text, including mismatches', () => {
    const html = renderToStaticMarkup(
      <VersionInspector
        backendFeatures={{
          core: { backend: '/', api: '9.9.9' },
          chat: { backend: '/', api: '1.0.0' },
        }}
      />,
    )
    expect(html).toContain('1 matched')
    expect(html).toContain('1 mismatched')
    expect(html).toContain('version mismatch')
  })

  it('lists recent transitions newest-first', () => {
    const html = renderToStaticMarkup(<VersionInspector transitions={TRANSITIONS} />)
    expect(html).toContain('Recent version changes')
    expect(html).toContain('1.0.0/stable → 1.1.0/stable')
    const sectionStart = html.indexOf('Recent version changes')
    expect(html.indexOf('chat', sectionStart)).toBeLessThan(html.indexOf('core', sectionStart))
  })

  it('omits the transitions section when there are none', () => {
    const html = renderToStaticMarkup(<VersionInspector transitions={[]} />)
    expect(html).not.toContain('Recent version changes')
  })
})
