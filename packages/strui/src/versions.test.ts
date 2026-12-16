import { describe, it, expect } from 'vitest'
import {
  STRUI_VERSION,
  FEATURE_VERSIONS,
  NEW_FEATURES,
  VERSION_STATES,
  compareFeatureVersions,
  getComponentFeature,
  getVersionState,
  isNewFeature,
  listFeatures,
  summarizeVersionState,
} from './versions'

// ── STRUI_VERSION ──────────────────────────────────────────────────

describe('STRUI_VERSION', () => {
  it('is a semver string', () => {
    expect(STRUI_VERSION).toMatch(/^\d+\.\d+\.\d+$/)
  })

  it('is currently 0.3.0', () => {
    expect(STRUI_VERSION).toBe('0.3.0')
  })
})

// ── FEATURE_VERSIONS ───────────────────────────────────────────────

describe('FEATURE_VERSIONS', () => {
  it('has core feature', () => {
    expect(FEATURE_VERSIONS.core).toBeDefined()
    expect(FEATURE_VERSIONS.core.backend).toBe('/')
    expect(FEATURE_VERSIONS.core.api).toBe('1.0.0')
  })

  it('has chat feature', () => {
    expect(FEATURE_VERSIONS.chat).toBeDefined()
    expect(FEATURE_VERSIONS.chat.components.length).toBeGreaterThan(0)
  })

  it('has models feature', () => {
    expect(FEATURE_VERSIONS.models).toBeDefined()
    expect(FEATURE_VERSIONS.models.backend).toBe('/models')
  })

  it('has training feature', () => {
    expect(FEATURE_VERSIONS.training).toBeDefined()
    expect(FEATURE_VERSIONS.training.backend).toBe('/training')
  })

  it('has tools feature', () => {
    expect(FEATURE_VERSIONS.tools).toBeDefined()
    expect(FEATURE_VERSIONS.tools.backend).toBe('/agents')
  })

  it('has knowledge feature', () => {
    expect(FEATURE_VERSIONS.knowledge).toBeDefined()
    expect(FEATURE_VERSIONS.knowledge.backend).toBe('/knowledge')
  })

  it('has layout feature', () => {
    expect(FEATURE_VERSIONS.layout).toBeDefined()
    expect(FEATURE_VERSIONS.layout.backend).toBe('/system')
  })

  it('has health feature', () => {
    expect(FEATURE_VERSIONS.health).toBeDefined()
    expect(FEATURE_VERSIONS.health.backend).toBe('/health')
  })

  it('has icons feature', () => {
    expect(FEATURE_VERSIONS.icons).toBeDefined()
    expect(FEATURE_VERSIONS.icons.components.length).toBeGreaterThan(50)
  })

  it('all features have backend field', () => {
    for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
      expect(info).toHaveProperty('backend')
      expect(typeof info.backend).toBe('string')
    }
  })

  it('all features have api version', () => {
    for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
      expect(info).toHaveProperty('api')
      expect(info.api).toMatch(/^\d+\.\d+\.\d+$/)
    }
  })

  it('all features have components array', () => {
    for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
      expect(info).toHaveProperty('components')
      expect(Array.isArray(info.components)).toBe(true)
    }
  })

  it('shared components across features are documented', () => {
    // Some components (StatusDot, StatCard, KpiGrid) appear in multiple features
    // This is intentional — they serve multiple domains
    const shared = ['StatusDot', 'StatCard', 'KpiGrid']
    for (const comp of shared) {
      const occurrences = Object.entries(FEATURE_VERSIONS).filter(([, info]) =>
        info.components.includes(comp),
      )
      expect(occurrences.length).toBeGreaterThanOrEqual(1)
    }
  })
})

// ── getComponentFeature ────────────────────────────────────────────

describe('getComponentFeature', () => {
  it('finds Button in core', () => {
    const result = getComponentFeature('Button')
    expect(result).toEqual({ feature: 'core', version: '1.0.0' })
  })

  it('finds MessageBubble in chat', () => {
    const result = getComponentFeature('MessageBubble')
    expect(result).toEqual({ feature: 'chat', version: '1.0.0' })
  })

  it('finds ModelPicker in models', () => {
    const result = getComponentFeature('ModelPicker')
    expect(result).toEqual({ feature: 'models', version: '1.0.0' })
  })

  it('finds IconSearch in icons', () => {
    const result = getComponentFeature('IconSearch')
    expect(result).toEqual({ feature: 'icons', version: '0.0.0' })
  })

  it('finds AppShell in layout', () => {
    const result = getComponentFeature('AppShell')
    expect(result).toEqual({ feature: 'layout', version: '1.0.0' })
  })

  it('returns null for unknown component', () => {
    expect(getComponentFeature('UnknownWidget')).toBeNull()
  })

  it('returns null for empty string', () => {
    expect(getComponentFeature('')).toBeNull()
  })
})

// ── listFeatures ───────────────────────────────────────────────────

describe('listFeatures', () => {
  it('returns array of features', () => {
    const features = listFeatures()
    expect(Array.isArray(features)).toBe(true)
    expect(features.length).toBeGreaterThan(0)
  })

  it('each entry has required fields', () => {
    const features = listFeatures()
    for (const f of features) {
      expect(f).toHaveProperty('name')
      expect(f).toHaveProperty('backend')
      expect(f).toHaveProperty('api')
      expect(f).toHaveProperty('componentCount')
      expect(typeof f.name).toBe('string')
      expect(typeof f.backend).toBe('string')
      expect(typeof f.api).toBe('string')
      expect(typeof f.componentCount).toBe('number')
    }
  })

  it('includes core feature', () => {
    const features = listFeatures()
    const core = features.find((f) => f.name === 'core')
    expect(core).toBeDefined()
    expect(core!.backend).toBe('/')
  })

  it('componentCount matches actual components', () => {
    const features = listFeatures()
    for (const f of features) {
      const actual = FEATURE_VERSIONS[f.name as keyof typeof FEATURE_VERSIONS]
      expect(f.componentCount).toBe(actual.components.length)
    }
  })

  it('returns all features', () => {
    expect(listFeatures().length).toBe(Object.keys(FEATURE_VERSIONS).length)
  })
})

// ── isNewFeature / NEW_FEATURES ────────────────────────────────────

describe('isNewFeature', () => {
  const NOW = Date.parse('2026-09-23T00:00:00Z')

  it('has documented features in NEW_FEATURES', () => {
    expect(Object.keys(NEW_FEATURES).length).toBeGreaterThan(0)
    for (const [name, meta] of Object.entries(NEW_FEATURES)) {
      expect(meta.releasedAt).toMatch(/^\d{4}-\d{2}-\d{2}/)
      expect(meta.windowDays).toBeGreaterThan(0)
      expect(name.length).toBeGreaterThan(0)
    }
  })

  it('returns true inside the freshness window', () => {
    const midWindow = new Date(NOW)
    midWindow.setDate(midWindow.getDate() + 1)
    expect(isNewFeature('consciousness', midWindow)).toBe(true)
  })

  it('returns false once the window expires', () => {
    const expired = new Date(NOW)
    expired.setDate(expired.getDate() + 90)
    expect(isNewFeature('consciousness', expired)).toBe(false)
  })

  it('returns false for unknown features', () => {
    expect(isNewFeature('nope', new Date(NOW))).toBe(false)
  })

  it('returns false for a feature released in the future', () => {
    const beforeRelease = new Date(Date.parse('2020-01-01T00:00:00Z'))
    expect(isNewFeature('consciousness', beforeRelease)).toBe(false)
  })
})

// ── Version state (lifecycle + dates) ──────────────────────────────

describe('version state', () => {
  it('every feature has a valid lifecycle state', () => {
    for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
      expect(VERSION_STATES).toContain(info.state)
      expect(typeof info.state, name).toBe('string')
    }
  })

  it('every feature has ISO releasedAt/updatedAt dates in order', () => {
    for (const [name, info] of Object.entries(FEATURE_VERSIONS)) {
      expect(info.releasedAt, name).toMatch(/^\d{4}-\d{2}-\d{2}$/)
      expect(info.updatedAt, name).toMatch(/^\d{4}-\d{2}-\d{2}$/)
      expect(info.updatedAt >= info.releasedAt, name).toBe(true)
    }
  })

  it('covers the twelve backend-only features with no components yet', () => {
    const backendOnly = [
      'feedback',
      'datasets',
      'souls',
      'memory',
      'multimodal',
      'vector',
      'security',
      'vm',
      'shell',
      'infer',
      'tokenizer',
      'benchmark',
    ]
    for (const name of backendOnly) {
      const info = FEATURE_VERSIONS[name]
      expect(info, name).toBeDefined()
      expect(info.backend, name).toBe(`/${name}`)
      expect(info.api, name).toBe('1.0.0')
      expect(info.components, name).toEqual([])
    }
  })

  it('getVersionState returns the state or null', () => {
    expect(getVersionState('core')).toBe('stable')
    expect(getVersionState('icons')).toBe('stable')
    expect(getVersionState('nope')).toBeNull()
  })

  it('listFeatures includes state and dates', () => {
    for (const f of listFeatures()) {
      expect(f).toHaveProperty('state')
      expect(f).toHaveProperty('releasedAt')
      expect(f).toHaveProperty('updatedAt')
    }
  })
})

// ── compareFeatureVersions / summarizeVersionState ─────────────────

describe('compareFeatureVersions', () => {
  it('matches equal versions', () => {
    expect(compareFeatureVersions('1.0.0', '1.0.0')).toBe('match')
  })

  it('flags different versions as mismatch', () => {
    expect(compareFeatureVersions('1.0.0', '2.0.0')).toBe('mismatch')
  })

  it('treats missing or placeholder versions as unknown', () => {
    expect(compareFeatureVersions('1.0.0', null)).toBe('unknown')
    expect(compareFeatureVersions('1.0.0', undefined)).toBe('unknown')
    expect(compareFeatureVersions('0.0.0', '0.0.0')).toBe('unknown')
    expect(compareFeatureVersions('', '1.0.0')).toBe('unknown')
  })
})

describe('summarizeVersionState', () => {
  it('counts states and reports all unknown without backend data', () => {
    const summary = summarizeVersionState()
    expect(summary.total).toBe(Object.keys(FEATURE_VERSIONS).length)
    expect(summary.byState.stable).toBe(summary.total)
    expect(summary.unknown).toBe(summary.total)
    expect(summary.matched).toBe(0)
    expect(summary.mismatched).toBe(0)
  })

  it('counts alignment against backend features', () => {
    const summary = summarizeVersionState({
      core: { api: '1.0.0' },
      chat: { api: '2.0.0' },
    })
    expect(summary.matched).toBe(1)
    expect(summary.mismatched).toBe(1)
    expect(summary.unknown).toBe(summary.total - 2)
  })
})
