const API_BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`)
  }
  return data
}

export function fetchHealth({ signal } = {}) {
  return request('/health', { signal })
}

export function fetchOverview({ signal } = {}) {
  return request('/analytics/overview', { signal })
}

export function fetchTrends(windowDays = 14, { signal } = {}) {
  return request(`/analytics/trends?window_days=${windowDays}`, { signal })
}

export function fetchRecommendations(includeHindsight = true, { signal } = {}) {
  return request(`/recommendations?include_hindsight=${includeHindsight}`, { signal })
}

export function fetchFeedback({ page = 1, pageSize = 10, sentiment = '', source = '', search = '', signal } = {}) {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) })
  if (sentiment) params.set('sentiment', sentiment)
  if (source) params.set('source', source)
  if (search) params.set('search', search)
  return request(`/feedback?${params.toString()}`, { signal })
}

export function submitPublicFeedback({ feedback_text, customer_id, product_category }) {
  return request('/feedback/submit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      feedback_text,
      customer_id: customer_id || 'anonymous',
      product_category: product_category || 'general',
    }),
  })
}

export function uploadCsv(file, isDemo = true) {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('is_demo', String(isDemo))
  return request('/feedback/upload', {
    method: 'POST',
    body: formData,
  })
}

export function runAnalysisBatch(batchSize = 20) {
  return request(`/feedback/analyze?batch_size=${batchSize}&sync_hindsight=true`, {
    method: 'POST',
  })
}

export function recallHindsight(query) {
  const params = new URLSearchParams({ query, limit: '6' })
  return request(`/memory/recall?${params.toString()}`)
}

export function fetchIntelligenceThemes({ signal } = {}) {
  return request('/intelligence/themes', { signal })
}

export function fetchThemeDetail(themeId) {
  return request(`/intelligence/themes/${encodeURIComponent(themeId)}`)
}

export function connectUnlinkedFeedback(batchSize = 10) {
  return request(`/intelligence/connect?batch_size=${batchSize}`, {
    method: 'POST',
  })
}

export function fetchSentimentSpikes({ signal } = {}) {
  return request('/v1/alerts/spikes', { signal })
}

export async function fetchExecutiveSummaryMarkdown(windowDays = 14) {
  const response = await fetch(`${API_BASE}/v1/reports/summary?format=markdown&window_days=${windowDays}`)
  if (!response.ok) {
    throw new Error(`Failed to generate summary (${response.status})`)
  }
  return response.text()
}
