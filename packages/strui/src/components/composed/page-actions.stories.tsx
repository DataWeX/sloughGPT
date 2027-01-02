import type { Meta, StoryObj } from '@storybook/react'

import { PageActions, PageActionsPrimary, PageActionsSecondary, PageActionsTrailing } from './page-actions'

const meta = {
  title: 'Composed/PageActions',
  component: PageActions,
  tags: ['autodocs'],
} satisfies Meta<typeof PageActions>

export default meta

type Story = StoryObj<typeof PageActions>

export const Default: Story = {
  render: () => (
    <PageActions>
      <PageActionsPrimary><button>Create</button></PageActionsPrimary>
      <PageActionsSecondary><button>Import</button></PageActionsSecondary>
      <PageActionsTrailing><button>More</button></PageActionsTrailing>
    </PageActions>
  ),
}