import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  connectUnlinkedFeedback,
  fetchExecutiveSummaryMarkdown,
  fetchFeedback,
  fetchHealth,
  fetchIntelligenceThemes,
  fetchOverview,
  fetchRecommendations,
  fetchSentimentSpikes,
  fetchThemeDetail,
  fetchTrends,
  recallHindsight,
  runAnalysisBatch,
  submitPublicFeedback,
  uploadCsv,
} from './api'

const SENTIMENT_COLORS = {
  positive: '#10b981',
  neutral: '#f59e0b',
  negative: '#ef4444',
}

const SIGNAL_LABELS = {
  confirmed_theme: 'Confirmed Theme',
  repeated_issue: 'Repeated Issue',
  possible_emerging: 'Possible Emerging',
  single_customer_signal: 'Single-Customer Signal',
}

function downloadMarkdownFile(filename, content) {
  const blob = new Blob([content], { type: 'text/markdown;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(url)
}

function buildRecommendationTicketMarkdown(rec) {
  const quotes = (rec.supporting_quotes || [])
    .map(
      (q) =>
        `- "${q.feedback_text}" — _source: \`${q.source}\`, date: \`${q.date}\`, id: \`${q.feedback_id}\`_`,
    )
    .join('\n')
  return [
    `## ${rec.title}`,
    '',
    `- **Priority:** ${rec.priority.toUpperCase()} (${SIGNAL_LABELS[rec.signal_type] || rec.signal_type})`,
    `- **Affected Product Area:** \`${rec.category}\``,
    `- **Supporting Feedback Count:** n=${rec.supporting_count} (${rec.unique_customers} unique customer(s))`,
    '',
    '### Rationale',
    rec.rationale,
    '',
    '### Supporting Customer Evidence',
    quotes || '- No quotes available.',
    '',
  ].join('\n')
}

function buildThemeTicketMarkdown(theme, evidence) {
  const quotes = (evidence || [])
    .map(
      (ev) =>
        `- "${ev.feedback_text}" — _customer: \`${ev.customer_ref}\`, source: \`${ev.source}\`, date: \`${ev.date}\`, id: \`${ev.feedback_id}\`_`,
    )
    .join('\n')
  return [
    `## [Issue] ${theme.canonical_name}`,
    '',
    `- **Status:** ${theme.status} (Trend: \`${theme.trend_direction}\`)`,
    `- **Affected Product Area:** \`${theme.product_area}\``,
    `- **Supporting Feedback Count:** n=${theme.report_count} (${theme.unique_customers} unique customer(s))`,
    `- **Observed Window:** ${theme.first_observed} to ${theme.last_observed}`,
    '',
    '### Rationale & Recommended Investigation',
    theme.recommended_investigation,
    '',
    '### Supporting Customer Evidence',
    quotes || '- No quotes available.',
    '',
  ].join('\n')
}

function IssueCard({ theme, isSelected, onInspect }) {
  const isMultiCustomer = theme.unique_customers >= 2
  return (
    <div className={`issue-card ${isSelected ? 'selected' : ''}`}>
      <div className="row-actions" style={{ justifyContent: 'space-between', marginBottom: '6px' }}>
        <div className="row-actions">
          <span className={`badge ${isMultiCustomer ? 'confirmed' : 'possible'}`}>
            {isMultiCustomer ? 'Multi-Customer Issue' : 'Single-Customer Signal'}
          </span>
          {isMultiCustomer && (
            <span className={`badge ${theme.trend_direction === 'increasing' ? 'increasing' : 'info'}`}>
              {theme.trend_direction}
            </span>
          )}
          <span className="pill">{theme.product_area}</span>
        </div>
        <button type="button" className="secondary" onClick={() => onInspect(theme.theme_id)}>
          {isSelected ? 'Hide Evidence' : 'Inspect Evidence'}
        </button>
      </div>

      <strong style={{ fontSize: '0.96rem', display: 'block', marginBottom: '4px' }}>
        {theme.canonical_name}
      </strong>
      <p className="subtitle" style={{ marginBottom: '8px' }}>{theme.summary}</p>
      <div className="kpi-sub">
        <strong>{theme.unique_customers}</strong> unique customer{theme.unique_customers === 1 ? '' : 's'} &bull;{' '}
        <strong>{theme.report_count}</strong> report{theme.report_count === 1 ? '' : 's'} &bull;{' '}
        {theme.first_observed} to {theme.last_observed}
      </div>
      <div className="row-actions" style={{ marginTop: '6px' }}>
        {theme.sources.map((src) => (
          <span className="pill" key={src}>{src}</span>
        ))}
      </div>
    </div>
  )
}

function EvidenceExplorerPanel({ detail, onClose, copiedKey, onCopy }) {
  if (!detail) return null
  const { theme, evidence } = detail
  const ticketMd = buildThemeTicketMarkdown(theme, evidence)
  return (
    <div className="evidence-panel">
      <div className="section-header">
        <div>
          <h3 style={{ margin: 0, fontSize: '1rem' }}>Evidence Explorer: {theme.canonical_name}</h3>
          <p className="subtitle">
            {theme.unique_customers} unique customer(s) &bull; {theme.report_count} linked report(s) &bull;{' '}
            {theme.first_observed} to {theme.last_observed}
          </p>
        </div>
        <div className="row-actions">
          <button
            type="button"
            className="secondary"
            onClick={() => onCopy(`theme-${theme.theme_id}`, ticketMd)}
          >
            {copiedKey === `theme-${theme.theme_id}` ? 'Copied!' : 'Copy Issue Markdown'}
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => downloadMarkdownFile(`${theme.theme_id}.md`, ticketMd)}
          >
            Download .md
          </button>
          <button type="button" className="secondary" onClick={onClose}>Close</button>
        </div>
      </div>

      <div className="banner" style={{ marginBottom: '12px' }}>
        <strong>Recommended Investigation:</strong> {theme.recommended_investigation}
      </div>

      {theme.hindsight_highlights?.length > 0 && (
        <div className="history-box">
          <strong>Historical Context (Hindsight Memory — distinct from direct evidence):</strong>
          <ul style={{ margin: '6px 0 0', paddingLeft: '18px' }}>
            {theme.hindsight_highlights.map((mem, idx) => (
              <li key={idx}>{mem}</li>
            ))}
          </ul>
        </div>
      )}

      <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--muted)', marginBottom: '6px' }}>
        Direct Supporting Customer Feedback ({evidence.length})
      </div>
      {evidence.map((ev) => (
        <div className="quote-box" key={ev.feedback_id}>
          <div className="row-actions" style={{ justifyContent: 'space-between' }}>
            <strong>"{ev.feedback_text}"</strong>
            <span className={`badge ${ev.link_status === 'confirmed' ? 'confirmed' : 'possible'}`}>
              {ev.link_status} ({ev.link_confidence.toFixed(2)})
            </span>
          </div>
          <div style={{ marginTop: '4px', fontSize: '0.82rem', color: '#cbd5e1' }}>
            <strong>Why AI connected this:</strong> {ev.explanation}
          </div>
          <div className="kpi-sub" style={{ marginTop: '4px' }}>
            Source: <strong>{ev.source}</strong> &bull; Date: {ev.date} &bull; Customer: {ev.customer_ref} &bull;{' '}
            Sentiment: {ev.sentiment || 'N/A'} &bull; ID: {ev.feedback_id}
          </div>
        </div>
      ))}
    </div>
  )
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [overview, setOverview] = useState(null)
  const [trends, setTrends] = useState(null)
  const [recommendations, setRecommendations] = useState(null)
  const [feedbackPage, setFeedbackPage] = useState(null)
  const [intelligence, setIntelligence] = useState(null)
  const [selectedThemeDetail, setSelectedThemeDetail] = useState(null)
  const [spikesData, setSpikesData] = useState(null)

  const [activeTab, setActiveTab] = useState('dashboard')
  const [windowDays, setWindowDays] = useState(14)
  const [page, setPage] = useState(1)
  const [sentimentFilter, setSentimentFilter] = useState('')
  const [sourceFilter, setSourceFilter] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [issueStatusFilter, setIssueStatusFilter] = useState('all')
  const [issueSearch, setIssueSearch] = useState('')

  const [formText, setFormText] = useState('')
  const [formCustomer, setFormCustomer] = useState('')
  const [formCategory, setFormCategory] = useState('general')
  const [submitResult, setSubmitResult] = useState(null)

  const [selectedFile, setSelectedFile] = useState(null)
  const [isDemoUpload, setIsDemoUpload] = useState(true)
  const [uploadResult, setUploadResult] = useState(null)
  const [analyzeResult, setAnalyzeResult] = useState(null)

  const [memoryQuery, setMemoryQuery] = useState('desktop slow freeze')
  const [memoryResults, setMemoryResults] = useState(null)
  const [expandedRecs, setExpandedRecs] = useState({})

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [copiedKey, setCopiedKey] = useState('')
  const abortRef = useRef(null)

  function copyText(key, value) {
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(value).catch(() => {})
    }
    setCopiedKey(key)
    setTimeout(() => setCopiedKey((prev) => (prev === key ? '' : prev)), 2000)
  }

  const loadDashboard = useCallback(async () => {
    if (abortRef.current) {
      abortRef.current.abort()
    }
    const controller = new AbortController()
    abortRef.current = controller
    const { signal } = controller

    setError('')
    try {
      const [h, ov, tr, recs, fb, intel, sp] = await Promise.all([
        fetchHealth({ signal }),
        fetchOverview({ signal }),
        fetchTrends(windowDays, { signal }),
        fetchRecommendations(true, { signal }),
        fetchFeedback({ page, pageSize: 10, sentiment: sentimentFilter, source: sourceFilter, search: searchQuery, signal }),
        fetchIntelligenceThemes({ signal }),
        fetchSentimentSpikes({ signal }),
      ])
      if (signal.aborted) return
      setHealth(h)
      setOverview(ov)
      setTrends(tr)
      setRecommendations(recs)
      setFeedbackPage(fb)
      setIntelligence(intel)
      setSpikesData(sp)
    } catch (err) {
      if (err?.name === 'AbortError') return
      setError(err.message || 'Failed to load dashboard data.')
    }
  }, [windowDays, page, sentimentFilter, sourceFilter, searchQuery])

  useEffect(() => {
    loadDashboard()
  }, [loadDashboard])

  async function handleUpload(e) {
    e.preventDefault()
    if (!selectedFile) return
    setBusy(true)
    setError('')
    setUploadResult(null)
    try {
      const res = await uploadCsv(selectedFile, isDemoUpload)
      setUploadResult(res)
      setPage(1)
      await loadDashboard()
    } catch (err) {
      setError(err.message || 'CSV upload failed.')
    } finally {
      setBusy(false)
    }
  }

  async function handleAnalyze() {
    setBusy(true)
    setError('')
    setAnalyzeResult(null)
    try {
      let totalProcessed = 0
      let totalAnalyzed = 0
      let totalRetained = 0
      const allErrors = []
      for (let i = 0; i < 10; i += 1) {
        const res = await runAnalysisBatch(5)
        totalProcessed += res.processed_count
        totalAnalyzed += res.analyzed_count
        totalRetained += res.hindsight_retained_count
        if (res.errors?.length) allErrors.push(...res.errors)
        if (res.processed_count < 5) break
      }
      setAnalyzeResult({
        processed_count: totalProcessed,
        analyzed_count: totalAnalyzed,
        hindsight_retained_count: totalRetained,
        errors: allErrors.slice(0, 10),
      })
      await loadDashboard()
    } catch (err) {
      setError(err.message || 'AI analysis failed.')
    } finally {
      setBusy(false)
    }
  }

  async function handlePublicSubmit(e) {
    e.preventDefault()
    if (!formText.trim()) return
    setBusy(true)
    setError('')
    setSubmitResult(null)
    try {
      const res = await submitPublicFeedback({
        feedback_text: formText.trim(),
        customer_id: formCustomer.trim() || 'anonymous',
        product_category: formCategory,
      })
      setSubmitResult(res)
      if (res.status === 'ingested') {
        setFormText('')
      }
      await loadDashboard()
    } catch (err) {
      setError(err.message || 'Failed to submit feedback.')
    } finally {
      setBusy(false)
    }
  }

  async function handleInspectTheme(themeId) {
    if (selectedThemeDetail?.theme?.theme_id === themeId) {
      setSelectedThemeDetail(null)
      return
    }
    setBusy(true)
    setError('')
    try {
      const detail = await fetchThemeDetail(themeId)
      setSelectedThemeDetail(detail)
    } catch (err) {
      setError(err.message || 'Failed to load theme evidence.')
    } finally {
      setBusy(false)
    }
  }

  async function handleConnectUnlinked() {
    setBusy(true)
    setError('')
    try {
      for (let i = 0; i < 6; i += 1) {
        const res = await connectUnlinkedFeedback(5)
        if (res.processed_count < 5) break
      }
      await loadDashboard()
    } catch (err) {
      setError(err.message || 'Failed to connect feedback themes.')
    } finally {
      setBusy(false)
    }
  }

  async function handleDownloadSummary() {
    setBusy(true)
    setError('')
    try {
      const md = await fetchExecutiveSummaryMarkdown(windowDays)
      downloadMarkdownFile(`feedback-summary-${windowDays}d.md`, md)
    } catch (err) {
      setError(err.message || 'Failed to download executive summary.')
    } finally {
      setBusy(false)
    }
  }

  async function handleMemorySearch(e) {
    e.preventDefault()
    if (!memoryQuery.trim()) return
    setBusy(true)
    setError('')
    try {
      const res = await recallHindsight(memoryQuery.trim())
      setMemoryResults(res)
    } catch (err) {
      setError(err.message || 'Hindsight memory recall failed.')
    } finally {
      setBusy(false)
    }
  }

  const sentimentChartData = overview
    ? [
        { name: 'Positive', value: overview.sentiment.positive, key: 'positive' },
        { name: 'Neutral', value: overview.sentiment.neutral, key: 'neutral' },
        { name: 'Negative', value: overview.sentiment.negative, key: 'negative' },
      ].filter((d) => d.value > 0)
    : []

  const allThemes = intelligence?.themes || []
  const multiCustomerThemes = allThemes.filter((t) => t.unique_customers >= 2)
  const singleCustomerThemes = allThemes.filter((t) => t.unique_customers === 1)
  const priorityThemes = multiCustomerThemes.slice(0, 4)
  const filteredThemes = allThemes.filter((t) => {
    if (issueStatusFilter === 'multi' && t.unique_customers < 2) return false
    if (issueStatusFilter === 'single' && t.unique_customers !== 1) return false
    if (issueSearch.trim()) {
      const q = issueSearch.toLowerCase()
      return (
        t.canonical_name.toLowerCase().includes(q) ||
        t.product_area.toLowerCase().includes(q) ||
        t.summary.toLowerCase().includes(q)
      )
    }
    return true
  })

  const unlinkedCount = overview && intelligence
    ? Math.max(0, overview.analyzed_count - intelligence.total_linked_feedback)
    : 0

  return (
    <>
      {/* Compact Top Navigation */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <h1>User Feedback Synthesizer</h1>
            <p className="subtitle">Product feedback intelligence, semantic clustering &amp; Hindsight memory</p>
          </div>

          <nav className="nav-tabs" aria-label="Primary navigation">
            {[
              { id: 'dashboard', label: 'Dashboard' },
              { id: 'issues', label: `Issues (${intelligence?.total_themes ?? 0})` },
              { id: 'explorer', label: 'Feedback Explorer' },
              { id: 'sources', label: 'Connect Sources' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          {health && (
            <div className="status-row">
              <span className={`pill ${health.database === 'connected' ? 'ok' : 'warn'}`}>
                DB: {health.database}
              </span>
              <span className={`pill ${health.groq_configured ? 'ok' : 'warn'}`}>
                Groq: {health.groq_configured ? 'Ready' : 'Missing'}
              </span>
              <span className={`pill ${health.hindsight_configured ? 'ok' : 'warn'}`}>
                Hindsight: {health.hindsight_configured ? health.hindsight_bank_id : 'Missing'}
              </span>
            </div>
          )}
        </div>
      </header>

      <main className="container">
        {error && <div className="banner error">{error}</div>}

        {/* ==================== DASHBOARD TAB ==================== */}
        {activeTab === 'dashboard' && (
          <>
            {overview && overview.demo_count > 0 && (
              <div className="banner warning">
                <strong>Data Provenance:</strong> {overview.data_notice}
              </div>
            )}

            {spikesData?.spikes?.length > 0 && (
              <div className="banner error">
                <strong>Sentiment Spike Alert (&ge;{spikesData.threshold_pct}% negative, n&ge;{spikesData.min_sample_size}):</strong>{' '}
                {spikesData.spikes.map((s) => `${s.product_area} (${s.negative_pct}%, n=${s.negative_n}/${s.total_n})`).join(' | ')}
              </div>
            )}

            {/* 1. Executive Overview */}
            {overview && (
              <section aria-label="Executive Overview">
                <div className="section-header">
                  <h2>1. Executive Overview</h2>
                  <div className="row-actions">
                    <button type="button" className="secondary" disabled={busy} onClick={handleDownloadSummary}>
                      Download Summary (.md)
                    </button>
                    {unlinkedCount > 0 && (
                      <button type="button" className="secondary" disabled={busy} onClick={handleConnectUnlinked}>
                        Connect Unlinked Feedback ({unlinkedCount})
                      </button>
                    )}
                  </div>
                </div>
                <div className="grid-kpi">
                  <div className="kpi-card">
                    <div className="kpi-label">Total Feedback</div>
                    <div className="kpi-value">{overview.total_feedback}</div>
                    <div className="kpi-sub">
                      Analysed: {overview.analyzed_count} &bull; Unanalysed: {overview.unanalyzed_count}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Unique Customers</div>
                    <div className="kpi-value">{overview.unique_customers}</div>
                    <div className="kpi-sub">Distinct customer IDs</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Feedback Assigned to Themes</div>
                    <div className="kpi-value">{intelligence?.total_linked_feedback ?? 0}</div>
                    <div className="kpi-sub">Out of {overview.analyzed_count} analysed</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Multi-Customer Issues</div>
                    <div className="kpi-value" style={{ color: 'var(--positive)' }}>
                      {intelligence?.multi_customer_themes ?? 0}
                    </div>
                    <div className="kpi-sub">&ge;2 independent customers</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Single-Customer Signals</div>
                    <div className="kpi-value">{intelligence?.single_customer_themes ?? 0}</div>
                    <div className="kpi-sub">1-customer isolated reports</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Total Themes</div>
                    <div className="kpi-value">{intelligence?.total_themes ?? 0}</div>
                    <div className="kpi-sub" style={{ color: 'var(--negative)' }}>
                      Negative: {overview.sentiment.negative_pct}% (n={overview.sentiment.negative})
                    </div>
                  </div>
                </div>
              </section>
            )}

            {/* 2. Priority / Emerging Issues & 3. Connected Feedback Intelligence */}
            {intelligence && (
              <section className="card">
                <div className="section-header">
                  <div>
                    <h2>2. Priority &amp; Emerging Issues</h2>
                    <p className="subtitle">
                      Click any issue to inspect direct customer feedback, AI connection reasoning, and Hindsight memory.
                    </p>
                  </div>
                  <button type="button" className="secondary" onClick={() => setActiveTab('issues')}>
                    View All Issues ({intelligence.total_themes})
                  </button>
                </div>

                {priorityThemes.length === 0 ? (
                  <p className="subtitle">
                    No multi-customer issues confirmed yet ({singleCustomerThemes.length} single-customer signal(s) tracked in Issues).
                  </p>
                ) : (
                  <div className="issue-grid">
                    {priorityThemes.map((t) => (
                      <IssueCard
                        key={t.theme_id}
                        theme={t}
                        isSelected={selectedThemeDetail?.theme?.theme_id === t.theme_id}
                        onInspect={handleInspectTheme}
                      />
                    ))}
                  </div>
                )}

                {singleCustomerThemes.length > 0 && (
                  <p className="kpi-sub" style={{ marginTop: '10px' }}>
                    {singleCustomerThemes.length} isolated single-customer signal(s) are kept separate from multi-customer issues — view them under the <strong>Issues</strong> tab.
                  </p>
                )}

                <EvidenceExplorerPanel
                  detail={selectedThemeDetail}
                  onClose={() => setSelectedThemeDetail(null)}
                  copiedKey={copiedKey}
                  onCopy={copyText}
                />

                <p className="kpi-sub" style={{ marginTop: '10px', marginBottom: 0 }}>
                  {intelligence.methodology_note}
                </p>
              </section>
            )}

            {/* 4. Sentiment and Feedback Trends (4 Charts) */}
            <section>
              <div className="section-header">
                <h2>3. Sentiment &amp; Feedback Trends</h2>
                <select value={windowDays} onChange={(e) => setWindowDays(Number(e.target.value))}>
                  <option value={7}>7-day windows</option>
                  <option value={14}>14-day windows</option>
                  <option value={30}>30-day windows</option>
                </select>
              </div>

              {trends?.low_data_warning && (
                <div className="banner warning">{trends.low_data_message}</div>
              )}

              <div className="grid-2">
                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="section-header">
                    <h2>Sentiment Distribution (n = {overview?.analyzed_count ?? 0})</h2>
                  </div>
                  {sentimentChartData.length === 0 ? (
                    <p className="subtitle">No analysed feedback yet.</p>
                  ) : (
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <PieChart>
                          <Pie
                            data={sentimentChartData}
                            dataKey="value"
                            nameKey="name"
                            cx="50%"
                            cy="50%"
                            innerRadius={52}
                            outerRadius={82}
                            label
                          >
                            {sentimentChartData.map((entry) => (
                              <Cell key={entry.key} fill={SENTIMENT_COLORS[entry.key]} />
                            ))}
                          </Pie>
                          <Tooltip />
                          <Legend />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>

                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="section-header">
                    <h2>Sentiment Over Time</h2>
                  </div>
                  {!trends || trends.daily_sentiment.length === 0 ? (
                    <p className="subtitle">No time-series data available yet.</p>
                  ) : (
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <AreaChart data={trends.daily_sentiment}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#222d47" />
                          <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} tickMargin={6} />
                          <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                          <Tooltip />
                          <Legend />
                          <Area type="monotone" dataKey="positive" stackId="1" stroke="#10b981" fill="#10b981" fillOpacity={0.35} />
                          <Area type="monotone" dataKey="neutral" stackId="1" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.35} />
                          <Area type="monotone" dataKey="negative" stackId="1" stroke="#ef4444" fill="#ef4444" fillOpacity={0.35} />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>

                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="section-header">
                    <h2>Emerging Issue Comparison</h2>
                    <span className="kpi-sub">
                      curr n={trends?.sample_size_current ?? 0} vs prev n={trends?.sample_size_previous ?? 0}
                    </span>
                  </div>
                  {!trends || trends.emerging_themes.length === 0 ? (
                    <p className="subtitle">Not enough theme data for comparison.</p>
                  ) : (
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <BarChart data={trends.emerging_themes.slice(0, 6)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#222d47" />
                          <XAxis dataKey="theme" stroke="#94a3b8" fontSize={11} interval={0} angle={-12} textAnchor="end" height={48} />
                          <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                          <Tooltip />
                          <Legend />
                          <Bar dataKey="previous_count" name="Previous Window" fill="#475569" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="current_count" name="Current Window" fill="#6366f1" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>

                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="section-header">
                    <h2>Issue Growth Over Time</h2>
                    <span className="kpi-sub">Cumulative linked reports</span>
                  </div>
                  {!intelligence || intelligence.issue_growth.length === 0 ? (
                    <p className="subtitle">No linked issue growth data yet.</p>
                  ) : (
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <LineChart data={intelligence.issue_growth}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#222d47" />
                          <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} tickMargin={6} />
                          <YAxis stroke="#94a3b8" fontSize={11} allowDecimals={false} />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="cumulative_reports" name="Cumulative Reports" stroke="#6366f1" strokeWidth={2} dot={{ r: 3 }} />
                          <Line type="monotone" dataKey="reports" name="Daily Reports" stroke="#10b981" strokeWidth={2} dot={{ r: 3 }} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              </div>
              {trends && (
                <p className="kpi-sub" style={{ marginBottom: '18px' }}>{trends.methodology_note}</p>
              )}
            </section>

            {/* 5. Evidence-backed Recommendations */}
            {recommendations && (
              <section className="card">
                <div className="section-header">
                  <div>
                    <h2>4. Evidence-Backed Recommendations</h2>
                    <p className="subtitle">{recommendations.disclaimer}</p>
                  </div>
                </div>
                {recommendations.recommendations.length === 0 ? (
                  <p className="subtitle">No recommendations yet. Analyse feedback to generate evidence-backed items.</p>
                ) : (
                  recommendations.recommendations.map((rec) => {
                    const isOpen = !!expandedRecs[rec.id]
                    return (
                      <div className="issue-card" key={rec.id} style={{ marginBottom: '10px' }}>
                        <div className="row-actions" style={{ justifyContent: 'space-between' }}>
                          <div className="row-actions">
                            <span className={`badge ${rec.priority}`}>{rec.priority}</span>
                            <span className={`badge ${rec.signal_type === 'confirmed_theme' ? 'confirmed' : rec.signal_type === 'single_customer_signal' ? 'neutral' : 'info'}`}>
                              {SIGNAL_LABELS[rec.signal_type] || rec.signal_type}
                            </span>
                            <strong>{rec.title}</strong>
                            <span className="pill">{rec.unique_customers} customer(s) &bull; n={rec.supporting_count}</span>
                            <span className="pill">{rec.category}</span>
                          </div>
                          <div className="row-actions">
                            <button
                              type="button"
                              className="secondary"
                              onClick={() => copyText(`rec-${rec.id}`, buildRecommendationTicketMarkdown(rec))}
                            >
                              {copiedKey === `rec-${rec.id}` ? 'Copied!' : 'Copy Issue'}
                            </button>
                            <button
                              type="button"
                              className="secondary"
                              onClick={() => downloadMarkdownFile(`${rec.id}-issue.md`, buildRecommendationTicketMarkdown(rec))}
                            >
                              .md
                            </button>
                            <button
                              type="button"
                              className="secondary"
                              onClick={() => setExpandedRecs((p) => ({ ...p, [rec.id]: !p[rec.id] }))}
                            >
                              {isOpen ? 'Hide Evidence' : `View Evidence (${rec.supporting_quotes.length})`}
                            </button>
                          </div>
                        </div>
                        <p className="subtitle" style={{ marginTop: '6px' }}>{rec.rationale}</p>
                        {isOpen && (
                          <div style={{ marginTop: '10px' }}>
                            {rec.supporting_quotes.map((q) => (
                              <div className="quote-box" key={q.feedback_id}>
                                <div>"{q.feedback_text}"</div>
                                <div className="kpi-sub">
                                  Source: {q.source} &bull; Date: {q.date} &bull; ID: {q.feedback_id}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )
                  })
                )}
              </section>
            )}

            {/* 6. Recent Feedback Activity */}
            {feedbackPage && (
              <section className="card">
                <div className="section-header">
                  <h2>5. Recent Feedback Activity</h2>
                  <button type="button" className="secondary" onClick={() => setActiveTab('explorer')}>
                    Open Full Explorer ({feedbackPage.total})
                  </button>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Source / Area</th>
                      <th>Feedback</th>
                      <th>Sentiment</th>
                    </tr>
                  </thead>
                  <tbody>
                    {feedbackPage.items.slice(0, 5).map((item) => (
                      <tr key={item.feedback_id}>
                        <td style={{ whiteSpace: 'nowrap' }}>{item.date}</td>
                        <td>
                          <span className="pill">{item.source}</span>
                          <div className="kpi-sub" style={{ marginTop: '3px' }}>{item.product_category}</div>
                        </td>
                        <td>{item.feedback_text}</td>
                        <td>
                          {item.analysis ? (
                            <span className={`badge ${item.analysis.sentiment}`}>{item.analysis.sentiment}</span>
                          ) : (
                            <span className="kpi-sub">Pending</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            )}
          </>
        )}

        {/* ==================== ISSUES TAB ==================== */}
        {activeTab === 'issues' && intelligence && (
          <section className="card">
            <div className="section-header">
              <div>
                <h2>All Themes &amp; Signals ({filteredThemes.length})</h2>
                <p className="subtitle">
                  Multi-Customer Issues: {intelligence.multi_customer_themes} &bull; Single-Customer Signals:{' '}
                  {intelligence.single_customer_themes} &bull; Feedback Assigned to Themes:{' '}
                  {intelligence.total_linked_feedback}
                </p>
              </div>
              <div className="row-actions">
                {unlinkedCount > 0 && (
                  <button type="button" className="secondary" disabled={busy} onClick={handleConnectUnlinked}>
                    Connect Unlinked ({unlinkedCount})
                  </button>
                )}
                <input
                  type="text"
                  placeholder="Filter issues..."
                  value={issueSearch}
                  onChange={(e) => setIssueSearch(e.target.value)}
                />
                <select value={issueStatusFilter} onChange={(e) => setIssueStatusFilter(e.target.value)}>
                  <option value="all">All Themes</option>
                  <option value="multi">Multi-Customer Issues</option>
                  <option value="single">Single-Customer Signals</option>
                </select>
              </div>
            </div>

            {filteredThemes.length === 0 ? (
              <p className="subtitle">No issue themes match the current filter.</p>
            ) : (
              <div className="issue-grid">
                {filteredThemes.map((t) => (
                  <IssueCard
                    key={t.theme_id}
                    theme={t}
                    isSelected={selectedThemeDetail?.theme?.theme_id === t.theme_id}
                    onInspect={handleInspectTheme}
                  />
                ))}
              </div>
            )}

            <EvidenceExplorerPanel
              detail={selectedThemeDetail}
              onClose={() => setSelectedThemeDetail(null)}
              copiedKey={copiedKey}
              onCopy={copyText}
            />
          </section>
        )}

        {/* ==================== FEEDBACK EXPLORER TAB ==================== */}
        {activeTab === 'explorer' && (
          <>
            <section className="card">
              <div className="section-header">
                <h2>Hindsight Historical Memory Search</h2>
              </div>
              <form className="row-actions" onSubmit={handleMemorySearch}>
                <input
                  type="text"
                  value={memoryQuery}
                  onChange={(e) => setMemoryQuery(e.target.value)}
                  placeholder="Recall historical feedback from Hindsight..."
                  style={{ minWidth: '280px', flex: 1 }}
                />
                <button type="submit" disabled={busy}>Recall Context</button>
              </form>
              {memoryResults && (
                <div style={{ marginTop: '10px' }}>
                  <div className="kpi-sub">Found {memoryResults.count} deduplicated memories:</div>
                  {memoryResults.results.map((m, idx) => (
                    <div className="quote-box" key={idx}>
                      <div>{m.text}</div>
                      {Object.keys(m.metadata || {}).length > 0 && (
                        <div className="kpi-sub">
                          Metadata: {Object.entries(m.metadata).map(([k, v]) => `${k}=${v}`).join(' | ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>

            {feedbackPage && (
              <section className="card">
                <div className="section-header">
                  <h2>Feedback Explorer (Total: {feedbackPage.total})</h2>
                  <div className="row-actions">
                    <input
                      type="text"
                      placeholder="Search feedback text..."
                      value={searchQuery}
                      onChange={(e) => { setSearchQuery(e.target.value); setPage(1) }}
                    />
                    <select value={sourceFilter} onChange={(e) => { setSourceFilter(e.target.value); setPage(1) }}>
                      <option value="">All Sources</option>
                      {(overview?.sources || []).map((s) => (
                        <option key={s.name} value={s.name}>{s.name} ({s.count})</option>
                      ))}
                    </select>
                    <select value={sentimentFilter} onChange={(e) => { setSentimentFilter(e.target.value); setPage(1) }}>
                      <option value="">All Sentiments</option>
                      <option value="positive">Positive</option>
                      <option value="neutral">Neutral</option>
                      <option value="negative">Negative</option>
                    </select>
                  </div>
                </div>

                <table>
                  <thead>
                    <tr>
                      <th>Date / Customer</th>
                      <th>Source / Category</th>
                      <th>Raw Feedback</th>
                      <th>AI Analysis</th>
                    </tr>
                  </thead>
                  <tbody>
                    {feedbackPage.items.map((item) => (
                      <tr key={item.feedback_id}>
                        <td style={{ whiteSpace: 'nowrap' }}>
                          {item.date}
                          <div className="kpi-sub">{item.customer_ref}</div>
                        </td>
                        <td>
                          <span className="pill">{item.source}</span>
                          <div className="kpi-sub" style={{ marginTop: '4px' }}>{item.product_category}</div>
                        </td>
                        <td>
                          {item.feedback_text}
                          {item.is_demo && <div className="kpi-sub">[Demo Data]</div>}
                        </td>
                        <td>
                          {item.analysis ? (
                            <div>
                              <span className={`badge ${item.analysis.sentiment}`}>{item.analysis.sentiment}</span>{' '}
                              <span className="kpi-sub">conf: {item.analysis.confidence.toFixed(2)}</span>
                              {item.analysis.uncertainty_reason && (
                                <div className="kpi-sub" style={{ color: '#fcd34d' }}>
                                  Uncertain: {item.analysis.uncertainty_reason}
                                </div>
                              )}
                            </div>
                          ) : (
                            <span className="kpi-sub">Pending analysis</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="row-actions" style={{ justifyContent: 'space-between', marginTop: '12px' }}>
                  <span className="kpi-sub">Page {feedbackPage.page} of {feedbackPage.total_pages}</span>
                  <div className="row-actions">
                    <button
                      type="button"
                      className="secondary"
                      disabled={page <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      className="secondary"
                      disabled={page >= feedbackPage.total_pages}
                      onClick={() => setPage((p) => p + 1)}
                    >
                      Next
                    </button>
                  </div>
                </div>
              </section>
            )}
          </>
        )}

        {/* ==================== CONNECT SOURCES TAB ==================== */}
        {activeTab === 'sources' && (
          <>
            <section className="card">
              <div className="section-header">
                <div>
                  <h2>CSV Batch Import &amp; AI Processing</h2>
                  <p className="subtitle">
                    Streaming CSV ingestion with schema validation, SHA-256 deduplication, Groq analysis, and Hindsight sync.
                  </p>
                </div>
              </div>
              <form className="row-actions" onSubmit={handleUpload}>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                <label className="row-actions" style={{ gap: '6px', fontSize: '0.84rem' }}>
                  <input
                    type="checkbox"
                    checked={isDemoUpload}
                    onChange={(e) => setIsDemoUpload(e.target.checked)}
                  />
                  Label as Demo / Sample Data
                </label>
                <button type="submit" disabled={busy || !selectedFile}>
                  {busy ? 'Working...' : 'Upload CSV'}
                </button>
                <button
                  type="button"
                  className="secondary"
                  disabled={busy || !overview || overview.unanalyzed_count === 0}
                  onClick={handleAnalyze}
                >
                  Analyse Pending ({overview?.unanalyzed_count ?? 0}) &amp; Sync Hindsight
                </button>
              </form>

              {uploadResult && (
                <div className="banner" style={{ marginTop: '12px', marginBottom: 0 }}>
                  Uploaded {uploadResult.total_rows} rows: <strong>{uploadResult.inserted_count} new</strong>,{' '}
                  <strong>{uploadResult.skipped_duplicates} duplicates skipped</strong>,{' '}
                  <strong>{uploadResult.invalid_rows} invalid</strong>.
                </div>
              )}

              {analyzeResult && (
                <div className="banner" style={{ marginTop: '12px', marginBottom: 0 }}>
                  Processed {analyzeResult.processed_count} items: <strong>{analyzeResult.analyzed_count} analysed</strong>,{' '}
                  <strong>{analyzeResult.hindsight_retained_count} retained in Hindsight</strong>.
                </div>
              )}
            </section>

            <section className="card">
              <div className="section-header">
                <div>
                  <h2>Public Customer Feedback Form</h2>
                  <p className="subtitle">
                    Collect customer feedback directly without CSV. Automatically deduplicates, analyses with Groq, connects themes, and retains in Hindsight.
                  </p>
                </div>
                <span className="pill ok">Live</span>
              </div>

              <form onSubmit={handlePublicSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '10px', maxWidth: '680px' }}>
                <div>
                  <label htmlFor="fb-text" className="kpi-label">Feedback *</label>
                  <textarea
                    id="fb-text"
                    rows={3}
                    required
                    minLength={3}
                    placeholder="Describe a bug, slow workflow, or feature request..."
                    value={formText}
                    onChange={(e) => setFormText(e.target.value)}
                  />
                </div>
                <div className="row-actions">
                  <div style={{ flex: 1 }}>
                    <label htmlFor="fb-cat" className="kpi-label">Product Area</label>
                    <select id="fb-cat" value={formCategory} onChange={(e) => setFormCategory(e.target.value)} style={{ width: '100%' }}>
                      <option value="general">general</option>
                      <option value="desktop">desktop</option>
                      <option value="checkout">checkout</option>
                      <option value="billing">billing</option>
                      <option value="mobile">mobile</option>
                      <option value="auth">auth</option>
                      <option value="performance">performance</option>
                      <option value="onboarding">onboarding</option>
                      <option value="search">search</option>
                      <option value="ui">ui</option>
                      <option value="export">export</option>
                    </select>
                  </div>
                  <div style={{ flex: 1 }}>
                    <label htmlFor="fb-cust" className="kpi-label">Customer ID / Email (hashed)</label>
                    <input
                      id="fb-cust"
                      type="text"
                      placeholder="e.g. customer@company.com"
                      value={formCustomer}
                      onChange={(e) => setFormCustomer(e.target.value)}
                      style={{ width: '100%' }}
                    />
                  </div>
                </div>
                <div className="row-actions">
                  <button type="submit" disabled={busy || formText.trim().length < 3}>
                    {busy ? 'Submitting & Analysing...' : 'Submit Feedback'}
                  </button>
                </div>
              </form>

              {submitResult && (
                <div className={`banner ${submitResult.status === 'duplicate' ? 'warning' : ''}`} style={{ marginTop: '12px', marginBottom: 0 }}>
                  <strong>Status: {submitResult.status.toUpperCase()}</strong> &bull; ID: <code>{submitResult.feedback_id}</code> &bull;{' '}
                  Source: <code>{submitResult.source}</code> &bull; Analysed: {submitResult.analyzed ? 'Yes' : 'No'} &bull;{' '}
                  Hindsight: {submitResult.hindsight_retained ? 'Yes' : 'No'}
                  {submitResult.analysis && (
                    <div style={{ marginTop: '4px' }}>
                      Sentiment: <span className={`badge ${submitResult.analysis.sentiment}`}>{submitResult.analysis.sentiment}</span>{' '}
                      (conf: {submitResult.analysis.confidence.toFixed(2)})
                    </div>
                  )}
                </div>
              )}
            </section>

            <section className="card">
              <div className="section-header">
                <h2>External REST API &amp; Future Integrations</h2>
              </div>
              <div className="source-grid">
                <div className="source-card">
                  <div>
                    <div className="row-actions" style={{ justifyContent: 'space-between', marginBottom: '6px' }}>
                      <strong>External REST API</strong>
                      <span className="pill ok">Live</span>
                    </div>
                    <p className="subtitle" style={{ marginBottom: '8px' }}>
                      Ingest from web widgets, desktop apps, or services via <code>POST /api/v1/feedback</code>.{' '}
                      Auth: {health?.ingest_key_configured ? 'X-API-Key Required' : 'Open (set INGEST_API_KEY in backend/.env)'}.
                    </p>
                    <div className="row-actions" style={{ marginBottom: '8px' }}>
                      <code style={{ fontSize: '0.76rem' }}>{`${window.location.origin}/api/v1/feedback`}</code>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => copyText('rest', `${window.location.origin}/api/v1/feedback`)}
                      >
                        {copiedKey === 'rest' ? 'Copied!' : 'Copy URL'}
                      </button>
                    </div>
                  </div>
                  <pre className="code-block">{`curl -X POST ${window.location.origin}/api/v1/feedback \\
  -H "Content-Type: application/json" \\${health?.ingest_key_configured ? '\n  -H "X-API-Key: <YOUR_INGEST_API_KEY>" \\' : ''}
  -d '{"feedback_text":"Desktop app freezes","source":"desktop_app","customer_id":"user_42","product_category":"desktop"}'`}</pre>
                </div>

                <div className="source-card">
                  <div>
                    <div className="row-actions" style={{ justifyContent: 'space-between', marginBottom: '6px' }}>
                      <strong>Zendesk Webhook</strong>
                      <span className="pill ok">Live</span>
                    </div>
                    <p className="subtitle" style={{ marginBottom: '8px' }}>
                      Normalizes nested or flat Zendesk ticket webhooks via <code>SupportTicketAdapter</code>.{' '}
                      Auth: {health?.ingest_key_configured ? 'X-API-Key Required' : 'Open (set INGEST_API_KEY in backend/.env)'}.
                    </p>
                    <div className="row-actions" style={{ marginBottom: '8px' }}>
                      <code style={{ fontSize: '0.76rem' }}>{`${window.location.origin}/api/v1/webhooks/zendesk`}</code>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => copyText('zendesk', `${window.location.origin}/api/v1/webhooks/zendesk`)}
                      >
                        {copiedKey === 'zendesk' ? 'Copied!' : 'Copy URL'}
                      </button>
                    </div>
                  </div>
                  <pre className="code-block">{`curl -X POST ${window.location.origin}/api/v1/webhooks/zendesk \\
  -H "Content-Type: application/json" \\${health?.ingest_key_configured ? '\n  -H "X-API-Key: <YOUR_INGEST_API_KEY>" \\' : ''}
  -d '{"ticket":{"id":1042,"subject":"Checkout hang","description":"Coupon freezes Safari","requester":{"email":"cust@acme.com"},"tags":["checkout"]}}'`}</pre>
                </div>

                <div className="source-card">
                  <div>
                    <div className="row-actions" style={{ justifyContent: 'space-between', marginBottom: '6px' }}>
                      <strong>Typeform Webhook</strong>
                      <span className="pill ok">Live</span>
                    </div>
                    <p className="subtitle" style={{ marginBottom: '8px' }}>
                      Normalizes Typeform survey responses via <code>SurveyAdapter</code>.{' '}
                      Auth: {health?.ingest_key_configured ? 'X-API-Key Required' : 'Open (set INGEST_API_KEY in backend/.env)'}.
                    </p>
                    <div className="row-actions" style={{ marginBottom: '8px' }}>
                      <code style={{ fontSize: '0.76rem' }}>{`${window.location.origin}/api/v1/webhooks/typeform`}</code>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => copyText('typeform', `${window.location.origin}/api/v1/webhooks/typeform`)}
                      >
                        {copiedKey === 'typeform' ? 'Copied!' : 'Copy URL'}
                      </button>
                    </div>
                  </div>
                  <pre className="code-block">{`curl -X POST ${window.location.origin}/api/v1/webhooks/typeform \\
  -H "Content-Type: application/json" \\${health?.ingest_key_configured ? '\n  -H "X-API-Key: <YOUR_INGEST_API_KEY>" \\' : ''}
  -d '{"form_response":{"submitted_at":"2026-12-25T10:00:00Z","hidden":{"customer_id":"user_99","product_category":"mobile"},"answers":[{"type":"text","text":"Mobile app logs me out"}]}}'`}</pre>
                </div>

                <div className="source-card">
                  <div className="row-actions" style={{ justifyContent: 'space-between' }}>
                    <strong>App Store &amp; Google Play</strong>
                    <span className="pill warn">Coming Soon</span>
                  </div>
                  <p className="subtitle">Scheduled review ingestion via AppReviewAdapter. Not yet operational.</p>
                </div>
              </div>
            </section>
          </>
        )}
      </main>
    </>
  )
}
