import { PageContainer } from '@/components/PageContainer'
import { KpiGrid, StatCard } from '@sloughgpt/strui'

export default function TokenizerLoading() {
  return (
    <PageContainer title="Tokenizer" subtitle="BPE tokenizer" loading loadingContent={
      <div className="space-y-4">
        <KpiGrid columns={4}>
          {Array.from({ length: 4 }).map((_, i) => (
            <StatCard key={i} label="Token" loading />
          ))}
        </KpiGrid>
        <StatCard loading />
      </div>
    }>
      <></>
    </PageContainer>
  )
}
