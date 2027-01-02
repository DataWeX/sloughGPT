import type { Meta, StoryObj } from '@storybook/react'

import { PageSection } from './page-section'

const meta = {
  title: 'Composed/PageSection',
  component: PageSection,
  tags: ['autodocs'],
} satisfies Meta<typeof PageSection>

export default meta

type Story = StoryObj<typeof PageSection>

export const Default: Story = {
  args: { title: 'Recent Activity', children: <p>Content</p> },
}