import type { Meta, StoryObj } from '@storybook/react'

import { SectionLabel } from './section-label'

const meta = {
  title: 'Composed/SectionLabel',
  component: SectionLabel,
  tags: ['autodocs'],
} satisfies Meta<typeof SectionLabel>

export default meta

type Story = StoryObj<typeof SectionLabel>

export const Default: Story = {
  args: { children: 'Metrics' },
}

export const Row: Story = {
  render: () => (
    <div className="str-safe-x flex flex-col gap-3 p-4 text-sm">
      <div>
        <SectionLabel>Metrics</SectionLabel>
        <p>One focal number per section.</p>
      </div>
      <div>
        <SectionLabel>Configuration</SectionLabel>
        <p>Secondary controls stay grouped.</p>
      </div>
    </div>
  ),
}