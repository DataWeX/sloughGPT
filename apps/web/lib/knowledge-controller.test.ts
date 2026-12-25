import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('./auth', () => ({
  useAuthStore: {
    getState: () => ({ token: null as string | null }),
  },
}))

vi.mock('./config', () => ({
  PUBLIC_API_URL: 'http://127.0.0.1:9',
}))

import { setupApiMocks, apiClient } from './__test-helper'
setupApiMocks()

import { knowledgeController } from './knowledge-controller'

describe('knowledgeController.list', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('GETs /knowledge and returns items', async () => {
    const items = [
      { id: 'k1', content: 'fact 1', topic: 'general', source: 'manual', url: '', timestamp: 1704067200, importance: 0.5, score: 0.0 },
      { id: 'k2', content: 'fact 2', topic: 'science', source: 'manual', url: '', timestamp: 1704153600, importance: 0.5, score: 0.0 },
    ]
    apiClient.apiGet.mockResolvedValue(items)

    const result = await knowledgeController.list()
    expect(result).toHaveLength(2)
    expect(result[0].content).toBe('fact 1')
    expect(result[0].topic).toBe('general')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge?limit=200&offset=0')
  })
})

describe('knowledgeController.add', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('POSTs to /knowledge with content and topic', async () => {
    const returned = { status: 'stored', content: 'new fact' }
    apiClient.apiPost.mockResolvedValue(returned)

    const item = await knowledgeController.add('new fact', 'custom')
    expect(item.status).toBe('stored')
    expect(item.content).toBe('new fact')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge', { content: 'new fact', topic: 'custom', auto_tag: false })
  })

  it('uses default topic when none specified', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'stored', content: 'plain' })

    await knowledgeController.add('plain')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge', { content: 'plain', topic: 'general', auto_tag: false })
  })
})

describe('knowledgeController.delete', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('DELETEs /knowledge/{id}', async () => {
    apiClient.apiDelete.mockResolvedValue({ error: undefined })

    await knowledgeController.delete('k1')
    expect(apiClient.apiDelete).toHaveBeenCalledWith('/knowledge/k1')
  })
})

describe('knowledgeController.search', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('GETs /knowledge/search with query param', async () => {
    const data = { results: [{ id: 'k1', content: 'fact about ai', topic: 'general', source: 'manual', url: '', timestamp: 0, importance: 0.5, score: 0.0 }] }
    apiClient.apiGet.mockResolvedValue(data)

    const result = await knowledgeController.search('ai')
    expect(result.results).toHaveLength(1)
    expect(result.results[0].topic).toBe('general')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/search?query=ai')
  })

  it('returns empty results when no match', async () => {
    apiClient.apiGet.mockResolvedValue({ results: [] })
    const data = await knowledgeController.search('nonexistent')
    expect(data.results).toEqual([])
  })
})

describe('knowledgeController.batchIngest', () => {
  beforeEach(() => { vi.clearAllMocks() })

  it('POSTs to /knowledge/batch with items', async () => {
    apiClient.apiPost.mockResolvedValue({ stored: 2 })

    const result = await knowledgeController.batchIngest([
      { content: 'fact a', source: 'chat' },
      { content: 'fact b' },
    ])
    expect(result.stored).toBe(2)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/batch', {
      items: [
        { content: 'fact a', source: 'chat' },
        { content: 'fact b' },
      ],
    })
  })
})

describe('knowledgeController.batchDelete', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs to /knowledge/batch-delete with IDs', async () => {
    apiClient.apiPost.mockResolvedValue({ deleted: 2 })

    const result = await knowledgeController.batchDelete(['id1', 'id2'])
    expect(result.deleted).toBe(2)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/batch-delete', { ids: ['id1', 'id2'] })
  })
})

describe('knowledgeController.suggestTopic', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs to /knowledge/suggest-topic and returns topic', async () => {
    apiClient.apiPost.mockResolvedValue({ topic: 'code', confidence: 'high' })

    const result = await knowledgeController.suggestTopic('def foo(): pass')
    expect(result.topic).toBe('code')
    expect(result.confidence).toBe('high')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/suggest-topic', { content: 'def foo(): pass' })
  })
})

describe('knowledgeController.related', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/{id}/related', async () => {
    const related = { items: [{ id: 'k2', content: 'related fact', topic: 'code', source: '', url: '', timestamp: 0, importance: 0.5, score: 0.0 }], count: 1 }
    apiClient.apiGet.mockResolvedValue(related)

    const result = await knowledgeController.related('k1', 5)
    expect(result.items).toHaveLength(1)
    expect(result.items[0].content).toBe('related fact')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/k1/related?top_k=5')
  })
})

describe('knowledgeController.trainAdapter', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs to /knowledge/train-adapter', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'trained', fact_count: 10, elapsed: 5.2, adapter_status: { adapter_exists: true, fact_count: 10 } })

    const result = await knowledgeController.trainAdapter()
    expect(result.status).toBe('trained')
    expect(result.fact_count).toBe(10)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/train-adapter')
  })
})

describe('knowledgeController.getAdapterStatus', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/adapter-status', async () => {
    apiClient.apiGet.mockResolvedValue({ adapter_exists: false, fact_count: 0, total_facts_available: 5 })

    const result = await knowledgeController.getAdapterStatus()
    expect(result.adapter_exists).toBe(false)
    expect(result.total_facts_available).toBe(5)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/adapter-status')
  })
})

describe('knowledgeController.update', () => {
  beforeEach(() => vi.clearAllMocks())

  it('PATCHs /knowledge/{id} with updates', async () => {
    apiClient.apiPatch.mockResolvedValue({ status: 'updated' })

    const result = await knowledgeController.update('k1', { content: 'new content', importance: 0.8 })
    expect(result.status).toBe('updated')
    expect(apiClient.apiPatch).toHaveBeenCalledWith('/knowledge/k1', { content: 'new content', importance: 0.8 })
  })

  it('PATCHs with empty updates object', async () => {
    apiClient.apiPatch.mockResolvedValue({ status: 'updated' })

    await knowledgeController.update('k1', {})
    expect(apiClient.apiPatch).toHaveBeenCalledWith('/knowledge/k1', {})
  })
})

describe('knowledgeController.stats', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/stats', async () => {
    apiClient.apiGet.mockResolvedValue({ total_items: 10, topics: { general: 5, science: 3 }, topic_count: 2, sources: { manual: 8 }, avg_importance: 0.5, searchable: true })

    const result = await knowledgeController.stats()
    expect(result.total_items).toBe(10)
    expect(result.topic_count).toBe(2)
    expect(result.avg_importance).toBe(0.5)
    expect(result.searchable).toBe(true)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/stats')
  })
})

describe('knowledgeController.topics', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/topics', async () => {
    apiClient.apiGet.mockResolvedValue({ topics: [{ name: 'general', count: 5 }], total: 5 })

    const result = await knowledgeController.topics()
    expect(result.topics).toHaveLength(1)
    expect(result.total).toBe(5)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/topics')
  })
})

describe('knowledgeController.context', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/context', async () => {
    apiClient.apiGet.mockResolvedValue({ context: 'the quick brown fox', count: 3 })

    const result = await knowledgeController.context()
    expect(result.context).toBe('the quick brown fox')
    expect(result.count).toBe(3)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/context')
  })
})

describe('knowledgeController.ingestUrl', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/ingest-url with url', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'ingested', url: 'https://example.com' })

    const result = await knowledgeController.ingestUrl('https://example.com')
    expect(result.status).toBe('ingested')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/ingest-url', { url: 'https://example.com' })
  })
})

describe('knowledgeController.ingestFile', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/ingest-file with FormData (raw)', async () => {
    const file = new File(['hello world'], 'test.txt', { type: 'text/plain' })
    apiClient.apiPost.mockResolvedValue({ status: 'stored', stored: 3, total_chunks: 3, topic: 'imported', filename: 'test.txt', file_size: 11 })

    const result = await knowledgeController.ingestFile(file)
    expect(result.stored).toBe(3)
    expect(apiClient.apiPost).toHaveBeenCalledWith(
      '/knowledge/ingest-file',
      expect.any(FormData),
      { raw: true },
    )
  })

  it('uses custom topic, chunkSize and overlap', async () => {
    const file = new File(['hello world'], 'test.txt', { type: 'text/plain' })
    apiClient.apiPost.mockResolvedValue({ status: 'stored', stored: 3, total_chunks: 3, topic: 'custom', filename: 'test.txt', file_size: 11 })

    await knowledgeController.ingestFile(file, 'custom', 250, 25)
    const call = apiClient.apiPost.mock.calls[0]
    const fd = call[1]
    expect(fd.get('topic')).toBe('custom')
    expect(fd.get('chunk_size')).toBe('250')
    expect(fd.get('overlap')).toBe('25')
    expect(call[2]).toEqual({ raw: true })
  })
})

describe('knowledgeController.searchFiles', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/search-files with query and options', async () => {
    apiClient.apiPost.mockResolvedValue({ results: [], indexed_files: 0, indexed_chunks: 0 })

    const result = await knowledgeController.searchFiles('ai', '.', ['ts', 'tsx'], 5)
    expect(result.results).toEqual([])
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/search-files', { query: 'ai', path: '.', extensions: ['ts', 'tsx'], top_k: 5 })
  })

  it('defaults extensions and topK', async () => {
    apiClient.apiPost.mockResolvedValue({ results: [], indexed_files: 0, indexed_chunks: 0 })

    await knowledgeController.searchFiles('ai')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/search-files', { query: 'ai', path: '.', extensions: undefined, top_k: 10 })
  })
})

describe('knowledgeController.checkDuplicate', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/check-duplicate with content and threshold', async () => {
    apiClient.apiPost.mockResolvedValue({ is_duplicate: true, best_match: 'existing fact', score: 0.92, threshold: 0.85 })

    const result = await knowledgeController.checkDuplicate('existing fact', 0.85)
    expect(result.is_duplicate).toBe(true)
    expect(result.score).toBe(0.92)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/check-duplicate', { content: 'existing fact', threshold: 0.85 })
  })

  it('uses default threshold', async () => {
    apiClient.apiPost.mockResolvedValue({ is_duplicate: false, best_match: null, score: 0.0, threshold: 0.85 })

    await knowledgeController.checkDuplicate('new fact')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/check-duplicate', { content: 'new fact', threshold: 0.85 })
  })
})

describe('knowledgeController.categorize', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/categorize with content', async () => {
    apiClient.apiPost.mockResolvedValue({ topic: 'code', suggestions: [{ topic: 'code', score: 0.9 }, { topic: 'general', score: 0.1 }] })

    const result = await knowledgeController.categorize('def foo(): pass')
    expect(result.topic).toBe('code')
    expect(result.suggestions).toHaveLength(2)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/categorize', { content: 'def foo(): pass' })
  })
})

describe('knowledgeController.gaps', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/gaps', async () => {
    apiClient.apiGet.mockResolvedValue({ gaps: [{ topic: 'physics', suggestion: 'add quantum mechanics' }], total_facts: 50, topics: ['general', 'science'] })

    const result = await knowledgeController.gaps()
    expect(result.gaps).toHaveLength(1)
    expect(result.total_facts).toBe(50)
    expect(result.topics).toEqual(['general', 'science'])
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/gaps')
  })
})

describe('knowledgeController.bulkIngest', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/bulk-ingest with items', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'done', added: 3, skipped: 0, errors: 0 })

    const result = await knowledgeController.bulkIngest(['fact a', 'fact b', 'fact c'])
    expect(result.added).toBe(3)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/bulk-ingest', { items: ['fact a', 'fact b', 'fact c'], topic: 'imported', source: 'bulk', dedup_threshold: 0.85 })
  })

  it('uses custom params', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'done', added: 1, skipped: 1, errors: 0 })

    await knowledgeController.bulkIngest(['fact a', 'fact b'], 'custom-topic', 'manual', 0.5)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/bulk-ingest', { items: ['fact a', 'fact b'], topic: 'custom-topic', source: 'manual', dedup_threshold: 0.5 })
  })
})

describe('knowledgeController.trainEmbedder', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/train-embedder', async () => {
    apiClient.apiPost.mockResolvedValue({ status: 'trained', texts_used: 100, epochs: 5, final_loss: 0.12, save_path: '/tmp/embedder.bin' })

    const result = await knowledgeController.trainEmbedder()
    expect(result.status).toBe('trained')
    expect(result.texts_used).toBe(100)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/train-embedder')
  })
})

describe('knowledgeController.getEmbedderStatus', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/embedder-status', async () => {
    apiClient.apiGet.mockResolvedValue({ trained: true, info: { embed_dim: 384, vocab_size: 10000, path: '/tmp/embedder.bin' } })

    const result = await knowledgeController.getEmbedderStatus()
    expect(result.trained).toBe(true)
    expect(result.info).not.toBeNull()
    expect(result.info!.embed_dim).toBe(384)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/embedder-status')
  })

  it('returns null info when untrained', async () => {
    apiClient.apiGet.mockResolvedValue({ trained: false, info: null })

    const result = await knowledgeController.getEmbedderStatus()
    expect(result.trained).toBe(false)
    expect(result.info).toBe(null)
  })
})

describe('knowledgeController.getDueReviews', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/reviews/due', async () => {
    apiClient.apiGet.mockResolvedValue({ due_ids: ['k1', 'k3'], stats: { due_count: 2, total_scheduled: 10 } })

    const result = await knowledgeController.getDueReviews()
    expect(result.due_ids).toEqual(['k1', 'k3'])
    expect(result.stats.due_count).toBe(2)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/reviews/due')
  })
})

describe('knowledgeController.scheduleReview', () => {
  beforeEach(() => vi.clearAllMocks())

  it('POSTs /knowledge/reviews/{id}/schedule with performance', async () => {
    apiClient.apiPost.mockResolvedValue({ item_id: 'k1', next_review: 1704153600 })

    const result = await knowledgeController.scheduleReview('k1', 4)
    expect(result.item_id).toBe('k1')
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/reviews/k1/schedule?performance=4')
  })

  it('encodes item ID in path', async () => {
    apiClient.apiPost.mockResolvedValue({ item_id: 'k%2F1', next_review: 1704153600 })

    await knowledgeController.scheduleReview('k/1', 3)
    expect(apiClient.apiPost).toHaveBeenCalledWith('/knowledge/reviews/k%2F1/schedule?performance=3')
  })
})

describe('knowledgeController.label', () => {
  beforeEach(() => vi.clearAllMocks())

  it('GETs /knowledge/label with text', async () => {
    apiClient.apiGet.mockResolvedValue({ label: 'positive', confidence: 0.95, reason: 'clear sentiment', scores: { positive: 0.95, negative: 0.05 } })

    const result = await knowledgeController.label('this is great')
    expect(result.label).toBe('positive')
    expect(result.confidence).toBe(0.95)
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/label?text=this%20is%20great')
  })

  it('encodes special characters in text', async () => {
    apiClient.apiGet.mockResolvedValue({ label: 'neutral', confidence: 0.5, reason: '', scores: {} })

    await knowledgeController.label('hello & goodbye?')
    expect(apiClient.apiGet).toHaveBeenCalledWith('/knowledge/label?text=hello%20%26%20goodbye%3F')
  })
})
