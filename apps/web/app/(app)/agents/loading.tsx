import { PageContainer } from '@/components/composed/PageContainer'
import { AgentsPageSkeleton } from '@/components/ui/PageSkeletons'

export default function AgentsLoading() {
  return (
    <PageContainer title="Agents" loading loadingContent={<AgentsPageSkeleton />}>
      <></>
    </PageContainer>
  )
}
