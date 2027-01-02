import type { Meta, StoryObj } from '@storybook/react'

import { StatusBanner } from './status-banner'

const meta = {
  title: 'Composed/StatusBanner',
  component: StatusBanner,
  tags: ['autodocs'],
  argTypes: {
    variant: { control: 'select', options: ['info', 'success', 'warning', 'error'] },
  },
} satisfies Meta<typeof StatusBanner>

export default meta

type Story = StoryObj<typeof StatusBanner>

export const Default: Story = {
  args: { variant: 'info', message: 'Changes saved.' },
}

export const AllVariants: StoryObj = {
  render: () => (
    <div className="str-safe-x flex flex-col gap-2 p-4 text-sm">
      <StatusBanner variant="info" message="Heads up: this is informational." />
      <StatusBanner variant="success" message="Sync complete." />
      <StatusBanner variant="warning" message="Storage is running low." />
      <StatusBanner variant="error" message="Upload failed." onRetry={() => {}} />
    </div>
  ),
}