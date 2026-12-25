'use client'

import {
  IconChat,
  IconSettings,
  IconTraining,
  IconAgents,
  IconActivity,
  IconCode,
  IconChart,
  IconBookmark,
  IconSparkle,
  IconThumbUp,
  IconGrid,
  IconClock,
} from '@/components/icons/NavIcons'
import type { ComponentType } from 'react'

/* ------------------------------------------------------------------ */
/*  Single source of truth for all navigation routes, sections,       */
/*  keyboard shortcuts, and command palette metadata.                  */
/* ------------------------------------------------------------------ */

export interface NavRoute {
  path: string
  labelKey: string
  shortcut?: string
  icon?: string
  description?: string
}

export interface NavSectionDef {
  labelKey: string
  routes: NavRoute[]
}

/** Sidebar sections + command palette grouping + keyboard shortcut labels */
export const NAV_SECTIONS: NavSectionDef[] = [
  {
    labelKey: 'nav.section.core',
    routes: [
      {
        path: '/chat',
        labelKey: 'nav.chat',
        shortcut: '1',
        icon: 'chat',
        description: 'Open chat',
      },
      {
        path: '/training',
        labelKey: 'nav.training',
        shortcut: '2',
        icon: 'training',
        description: 'Train models',
      },
      {
        path: '/training/runs',
        labelKey: 'nav.training_runs',
        icon: 'clock',
        description: 'View all training runs',
      },
      {
        path: '/datasets',
        labelKey: 'nav.datasets',
        shortcut: '3',
        icon: 'chart',
        description: 'Manage datasets',
      },
      {
        path: '/models',
        labelKey: 'nav.models',
        icon: 'grid',
        description: 'Browse & switch models',
      },
      {
        path: '/knowledge',
        labelKey: 'nav.knowledge',
        shortcut: '4',
        icon: 'search',
        description: 'Knowledge & memory',
      },
    ],
  },
  {
    labelKey: 'nav.section.ai',
    routes: [
      {
        path: '/agents',
        labelKey: 'nav.agents',
        shortcut: '5',
        icon: 'agents',
        description: 'Manage agents',
      },
      {
        path: '/souls',
        labelKey: 'nav.souls',
        shortcut: '6',
        icon: 'brain',
        description: 'Soul artifacts, checkpoints & weights',
      },
      {
        path: '/consciousness',
        labelKey: 'nav.consciousness',
        icon: 'brain',
        description: 'Consciousness dashboard',
      },
    ],
  },
  {
    labelKey: 'nav.section.system',
    routes: [
      {
        path: '/monitoring',
        labelKey: 'nav.monitoring',
        shortcut: '7',
        icon: 'activity',
        description: 'System status & errors',
      },
      {
        path: '/settings',
        labelKey: 'nav.settings',
        shortcut: 'shift+A',
        icon: 'settings',
        description: 'App settings',
      },
      {
        path: '/developer',
        labelKey: 'nav.developer',
        icon: 'code',
        description: 'Files, voice & shell',
      },
      {
        path: '/shortcuts',
        labelKey: 'nav.shortcuts',
        icon: 'settings',
        description: 'Keyboard shortcuts reference',
      },
    ],
  },
  {
    labelKey: 'nav.section.tools',
    routes: [
      {
        path: '/feedback',
        labelKey: 'nav.feedback',
        icon: 'activity',
        description: 'Feedback analytics',
      },
      {
        path: '/planner',
        labelKey: 'nav.planner',
        icon: 'grid',
        description: 'Planner board + notes',
      },
      {
        path: '/plugins-cloud',
        labelKey: 'nav.plugins_cloud',
        icon: 'settings',
        description: 'Plugins & cloud training',
      },
      { path: '/adapters', labelKey: 'nav.adapters', icon: 'grid', description: 'Adapter management' },
      { path: '/calendar', labelKey: 'nav.calendar', icon: 'clock', description: 'Calendar view' },
      { path: '/files', labelKey: 'nav.files', icon: 'code', description: 'File browser' },
      { path: '/kanban', labelKey: 'nav.kanban', icon: 'grid', description: 'Kanban board' },
      { path: '/magazine', labelKey: 'nav.magazine', icon: 'chart', description: 'Magazine view' },
      { path: '/multimodal', labelKey: 'nav.multimodal', icon: 'chat', description: 'Multimodal' },
      { path: '/profile', labelKey: 'nav.profile', icon: 'settings', description: 'User profile' },
      { path: '/tokenizer', labelKey: 'nav.tokenizer', icon: 'code', description: 'Tokenizer' },
      { path: '/vector', labelKey: 'nav.vector', icon: 'chart', description: 'Vector store' },
      { path: '/workspaces', labelKey: 'nav.workspaces', icon: 'activity', description: 'Workspaces' },
      { path: '/dataset', labelKey: 'nav.dataset', icon: 'chart', description: 'Dataset detail' },
      { path: '/benchmark', labelKey: 'nav.benchmark', icon: 'activity', description: 'Benchmarks' },
    ],
  },
  {
    labelKey: 'nav.section.workspace',
    routes: [
      {
        path: '/workspace',
        labelKey: 'nav.workspace_dashboard',
        icon: 'activity',
        description: 'Members, data, usage & settings',
      },
    ],
  },
]

/** Flat route map for shortcut lookup: shortcut → path */
export const SHORTCUT_TO_PATH: Record<string, string> = {}
for (const section of NAV_SECTIONS) {
  for (const route of section.routes) {
    if (route.shortcut) SHORTCUT_TO_PATH[route.shortcut] = route.path
  }
}

/** Flat list for command palette (preserves section order) */
export const ALL_ROUTES: NavRoute[] = NAV_SECTIONS.flatMap((s) => s.routes)

/** Sidebar icon map — keyed by path */
export const SIDEBAR_ICONS: Record<string, ComponentType<{ className?: string }>> = {
  '/chat': IconChat,
  '/training': IconTraining,
  '/training/runs': IconClock,
  '/datasets': IconChart,
  '/models': IconGrid,
  '/knowledge': IconBookmark,
  '/agents': IconAgents,
  '/souls': IconSparkle,
  '/monitoring': IconActivity,
  '/settings': IconSettings,
  '/developer': IconCode,
  '/feedback': IconThumbUp,
  '/planner': IconGrid,
  '/workspace': IconActivity,
  '/plugins-cloud': IconSettings,
  '/adapters': IconGrid,
  '/calendar': IconClock,
  '/files': IconCode,
  '/kanban': IconGrid,
  '/magazine': IconChart,
  '/multimodal': IconChat,
  '/profile': IconSettings,
  '/tokenizer': IconCode,
  '/vector': IconChart,
  '/workspaces': IconActivity,
  '/dataset': IconChart,
  '/benchmark': IconActivity,
  '/consciousness': IconSparkle,
  '/shortcuts': IconSettings,
}
