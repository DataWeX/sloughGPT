import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import { JobStatusCard } from './JobStatusCard'
import type { TrainingJob } from '@/lib/training-controller'

const runningJob: TrainingJob = {
  id: 'job-1',
  name: 'fine-tune',
  status: 'running',
  progress: 45,
  created_at: new Date(Date.now() - 60_000).toISOString(),
  model: 'test-model',
  dataset: 'test-dataset',
  epochs: 10,
  current_epoch: 3,
  global_step: 100,
}

function renderCard(job: TrainingJob) {
  return render(
    <JobStatusCard
      job={job}
      badge={null}
      onResume={vi.fn()}
      onStop={vi.fn()}
      onLoadCheckpoint={vi.fn()}
      onDownloadCheckpoint={vi.fn()}
      onTryInChat={vi.fn()}
    />,
  )
}

describe('JobStatusCard', () => {
  it('renders an accessible progressbar with the current job progress', () => {
    const { container } = renderCard(runningJob)
    const bar = screen.getByRole('progressbar')
    expect(bar).toHaveAttribute('aria-valuenow', '45')
    expect(container.textContent).toContain('45%')
  })

  it('renders a pulsing status dot while the job runs', () => {
    const { container } = renderCard(runningJob)
    expect(container.querySelector('.animate-ping')).not.toBeNull()
  })
})
