import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { Field } from './form'

describe('Field', () => {
  it('renders children', () => {
    const html = renderToStaticMarkup(<Field><input /></Field>)
    expect(html).toContain('<input')
  })

  it('renders label as uppercase bound above control', () => {
    const html = renderToStaticMarkup(
      <Field id="name" label="Name"><input id="name" /></Field>,
    )
    expect(html).toContain('<label')
    expect(html).toContain('for="name"')
    expect(html).toContain('uppercase')
    expect(html).toContain('tracking-wider')
  })

  it('renders description below control', () => {
    const html = renderToStaticMarkup(
      <Field id="name" label="Name" description="Enter your name"><input id="name" /></Field>,
    )
    expect(html).toContain('Enter your name')
    expect(html).toContain('id="name-description"')
  })

  it('renders error as alert and hides description', () => {
    const html = renderToStaticMarkup(
      <Field id="name" label="Name" error="Too short" description="Enter your name">
        <input id="name" />
      </Field>,
    )
    expect(html).toContain('Too short')
    expect(html).toContain('role="alert"')
    expect(html).toContain('id="name-error"')
    expect(html).not.toContain('Enter your name')
    expect(html).not.toContain('id="name-description"')
  })

  it('renders required asterisk on label', () => {
    const html = renderToStaticMarkup(
      <Field id="name" label="Name" required><input id="name" /></Field>,
    )
    expect(html).toContain('aria-hidden="true"')
    expect(html).toContain('*')
  })

  it('applies size gap class', () => {
    const sm = renderToStaticMarkup(<Field size="sm"><input /></Field>)
    const md = renderToStaticMarkup(<Field size="md"><input /></Field>)
    const lg = renderToStaticMarkup(<Field size="lg"><input /></Field>)
    expect(sm).toContain('space-y-1')
    expect(md).toContain('space-y-2')
    expect(lg).toContain('space-y-3')
  })

  it('passes className to wrapper', () => {
    const html = renderToStaticMarkup(<Field className="my-field"><input /></Field>)
    expect(html).toContain('my-field')
  })

  it('renders no label or error text when absent', () => {
    const html = renderToStaticMarkup(<Field><input /></Field>)
    expect(html).not.toContain('<label')
    expect(html).not.toContain('role="alert"')
  })
})
