import { PageContainer } from '@/components/composed/PageContainer'
import { PageSkeleton } from '@/components/ui/PageSkeleton'

export default function DeveloperLoading() {
  return (
    <PageContainer title="Developer" loading loadingContent={<PageSkeleton cards={3} header={false} />}>
      <></>
    </PageContainer>
  )
}
