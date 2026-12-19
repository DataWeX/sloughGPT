import { PageContainer } from '@/components/PageContainer'
import { KpiGrid, StatCard } from '@sloughgpt/strui'

export default function SoulsLoading() {
  return (
    <PageContainer title="Souls" subtitle="Personality management" loading loadingContent={
      <div className="space-y-4">
        <KpiGrid columns={4}>
          {Array.from({ length: 4 }).map((_, i) => (
            <StatCard key={i} label="Soul" loading />
          ))}
        </KpiGrid>
        <StatCard loading />
      </div>
    }>
      <></>
    </PageContainer>
  )
}
