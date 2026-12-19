import { PageContainer } from '@/components/PageContainer'
import { KpiGrid, StatCard } from '@sloughgpt/strui'

export default function MonitoringLoading() {
  return (
    <PageContainer title="System Health" loading loadingContent={
      <div className="space-y-4">
        <KpiGrid columns={4}>
          {Array.from({ length: 4 }).map((_, i) => (
            <StatCard key={i} label="Metric" loading />
          ))}
        </KpiGrid>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <StatCard loading />
          <StatCard loading />
        </div>
      </div>
    }>
      <></>
    </PageContainer>
  )
}
