import { PageContainer } from '@/components/composed/PageContainer'
import { VectorPageSkeleton } from '@/components/ui/PageSkeletons'

export default function VectorLoading() {
  return (
    <PageContainer title="Vector" loading loadingContent={<VectorPageSkeleton />}>
      <></>
    </PageContainer>
  )
}
