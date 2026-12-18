#!/usr/bin/env node
/**
 * SloQML CLI.
 *
 *   npx sloqml compile examples/settings-page.json --provider web
 *   npx sloqml compile examples/settings-page.json --provider mobile
 *
 * Reads a JSON schema file, compiles it, prints the emitted TSX to stdout.
 */

import { readFileSync } from 'node:fs'
import { compile } from './compiler'

type Provider = 'web' | 'mobile'

function parseArgs(argv: string[]): { cmd: string; input?: string; provider?: Provider } {
  const cmd = argv.find((a) => a === 'compile') ?? argv[2]
  let input: string | undefined
  let provider: Provider | undefined
  for (let i = 3; i < argv.length; i++) {
    const a = argv[i]
    if (a.startsWith('--provider=')) {
      provider = a.slice('--provider='.length) as Provider
    } else if (a === '--provider' && i + 1 < argv.length) {
      provider = argv[++i] as Provider
    } else if (!a.startsWith('--') && !input) {
      input = a
    }
  }
  return { cmd, input, provider }
}

const { cmd, input, provider } = parseArgs(process.argv)

if (cmd !== 'compile') {
  console.error('Usage: sloqml compile <file.json> --provider web|mobile')
  process.exit(2)
}

if (!input) {
  console.error('Error: missing input file')
  process.exit(2)
}

if (!provider || (provider !== 'web' && provider !== 'mobile')) {
  console.error('Error: --provider must be web or mobile')
  process.exit(2)
}

let doc: unknown
try {
  doc = JSON.parse(readFileSync(input, 'utf8'))
} catch (e) {
  console.error(`Error: failed to read ${input}: ${(e as Error).message}`)
  process.exit(1)
}

const { source, diagnostics } = compile(doc as any, { provider })

for (const d of diagnostics) {
  console.error(d)
}

process.stdout.write(source)
