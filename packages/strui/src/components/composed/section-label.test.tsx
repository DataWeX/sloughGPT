import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'

import { SectionLabel } from './section-label'

describe('SectionLabel', () => {
  it('renders its children', () => {
    expect(renderToStaticMarkup(<SectionLabel>Metrics</SectionLabel>)).toContain('Metrics')
  })

  it('uses the uppercase micro-label treatment', () => {
    const html = renderToStaticMarkup(<SectionLabel>Metrics</SectionLabel>)
    expect(html).toContain('uppercase')
    expect(html).toContain('tracking-wider')
  })

  it('merges className', () => {
    const html = renderToStaticMarkup(<SectionLabel className="text-danger">x</SectionLabel>)
    expect(html).toContain('text-danger')
  })
})