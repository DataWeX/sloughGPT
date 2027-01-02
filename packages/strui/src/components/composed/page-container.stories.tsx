import type { Meta, StoryObj } from '@storybook/react'

import { PageContainer } from './page-container'

const meta = {
  title: 'Composed/PageContainer',
  component: PageContainer,
  tags: ['autodocs'],
} satisfies Meta<typeof PageContainer>

export default meta

type Story = StoryObj<typeof PageContainer>

export const Default: Story = {
  render: (args) => (
    <PageContainer {...args} header={<h1>Settings</h1>}>
      <p>Page content lives here.</p>
    </PageContainer>
  ),
  args: { toolbar: <input placeholder="Search..." /> },
}

export const Loading: Story = {
  render: () => (
    <PageContainer header={<h1>Settings</h1>} loading skeleton={<div className="h-32 animate-pulse rounded-lg bg-muted" />}>
      <p>Should not render</p>
    </PageContainer>
  ),
}

export const Error: Story = {
  render: () => (
    <PageContainer header={<h1>Settings</h1>} error="Failed to load settings" onRetry={() => {}}>
      <p>Should not render</p>
    </PageContainer>
  ),
}

export const Empty: Story = {
  render: () => (
    <PageContainer header={<h1>Datasets</h1>} empty emptyMessage="No datasets yet" emptyDescription="Add one to get started.">
      <p>Should not render</p>
    </PageContainer>
  ),
}