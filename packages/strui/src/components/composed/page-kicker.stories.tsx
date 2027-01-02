import type { Meta, StoryObj } from '@storybook/react'

import { PageKicker } from './page-kicker'

const meta = {
  title: 'Composed/PageKicker',
  component: PageKicker,
  tags: ['autodocs'],
} satisfies Meta<typeof PageKicker>

export default meta

type Story = StoryObj<typeof PageKicker>

export const Default: Story = {
  args: { children: 'Knowledge' },
}

export const Tones: Story = {
  render: () => (
    <div className="str-safe-x flex flex-col gap-2 p-4 text-sm">
      <PageKicker tone="default">Default</PageKicker>
      <PageKicker tone="primary">Primary</PageKicker>
      <PageKicker tone="accent">Accent</PageKicker>
    </div>
  ),
}