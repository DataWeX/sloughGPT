import { PageContainer } from '@/components/composed/PageContainer'
import { PageSkeleton } from '@/components/ui/PageSkeleton'

export default function AdaptersLoading() {
  return (
    <PageContainer title="Adapters" loading loadingContent={<PageSkeleton cards={2} header={false} />}>
      <></>
    </PageContainer>
  )
}
