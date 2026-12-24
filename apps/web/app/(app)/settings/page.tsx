'use client'
export const dynamic = 'force-dynamic'

/**
 * Settings — composition root.
 *
 * State and IO live in `useSettingsWorkbench`; rendering lives in the
 * `settings-*` siblings next to this file. Only the page shell belongs
 * here: the container and the section order.
 */
import { PageContainer } from '@/components/composed/PageContainer'
import { useSettingsWorkbench } from './useSettingsWorkbench'
import { SettingsSection } from './settings-ui'
import { SettingsAppearance } from './settings-appearance'
import { SettingsConnection } from './settings-connection'
import { SettingsInteraction } from './settings-interaction'
import { SettingsSystem } from './settings-system'
import { SettingsProcess } from './settings-process'
import { SettingsTraining } from './settings-training'
import { SettingsDangerZone } from './settings-danger-zone'

export default function SettingsPage() {
  const wb = useSettingsWorkbench()

  // Two-level disclosure (card 20261123_141032): everyday sections stay
  // open, advanced ones start collapsed so the page scans as 3 rows
  // instead of a 4,792px wall of cards. No route or component changed —
  // only how much of each section is staged.
  return (
    <PageContainer title="Settings">
      <SettingsSection title="Appearance" description="Theme, palette and language" defaultOpen>
        <SettingsAppearance wb={wb} />
      </SettingsSection>
      <SettingsSection title="Connection" description="Model providers and endpoints" defaultOpen>
        <SettingsConnection wb={wb} />
      </SettingsSection>
      <SettingsSection
        title="Interaction"
        description="Chat commands and keyboard shortcuts"
        defaultOpen
      >
        <SettingsInteraction wb={wb} />
      </SettingsSection>
      <SettingsSection title="System" description="System information and version inspector">
        <SettingsSystem wb={wb} />
      </SettingsSection>
      <SettingsSection title="Process" description="Process isolation and guards">
        <SettingsProcess wb={wb} />
      </SettingsSection>
      <SettingsSection title="Training" description="Training defaults">
        <SettingsTraining wb={wb} />
      </SettingsSection>
      <SettingsSection title="Danger zone" description="Destructive actions">
        <SettingsDangerZone wb={wb} />
      </SettingsSection>
    </PageContainer>
  )
}
