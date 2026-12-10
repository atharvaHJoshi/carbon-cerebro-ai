import React, { useEffect, useMemo, useState } from 'react'
import { api } from './api'

const MODES = [
  { id: 'auto', label: 'Auto', hint: 'Auto-switch by prompt' },
  { id: 'eco', label: 'Eco', hint: 'Lowest carbon/energy' },
  { id: 'balanced', label: 'Balanced', hint: 'Quality + savings' },
  { id: 'quality', label: 'Quality', hint: 'Best answer' },
  { id: 'manual', label: 'Manual', hint: 'You pick the model' },
]

function analyzePromptLocally(prompt) {
  const text = (prompt || '').trim()
  const words = text ? text.split(/\s+/).length : 0
  const chars = text.length
  const lower = text.toLowerCase()
  const codeLike = /```|def |class |function |import |const |let |sql|traceback|error|{|\}|;/.test(lower)
  const reasoningLike = /why|explain|analy|compare|evaluate|prove|step by step|trade-?off|design|architect/.test(lower)
  const creativeLike = /write|story|poem|draft|brainstorm|ideas|marketing|email/.test(lower)
  const shortFact = words > 0 && words <= 18 && !reasoningLike && !codeLike
  // complexity score 0..1
  let complexity = 0.25
  if (words > 40) complexity += 0.15
  if (words > 120) complexity += 0.2
  if (reasoningLike) complexity += 0.25
  if (codeLike) complexity += 0.2
  if (creativeLike) complexity += 0.1
  if (shortFact) complexity = 0.18
  complexity = Math.max(0.05, Math.min(1, complexity))
  const level = complexity < 0.3 ? 'low' : complexity < 0.65 ? 'medium' : 'high'
  const intent = codeLike ? 'code' : reasoningLike ? 'reasoning' : creativeLike ? 'creative' : shortFact ? 'quick' : 'general'
  return { words, chars, complexity, level, intent, codeLike, reasoningLike, shortFact }
}

function pickAutoConfig(signal, models) {
  // Choose strategy/weights/model preference based on prompt signal.
  // We prefer leaving model=null so backend router makes the final carbon-aware choice,
  // but we steer it with weights/strategy/constraints and a suggested model for transparency.
  const hasTiny = models.some((m) => m.id === 'tinygpt')
  const hasLlama = models.some((m) => m.id === 'llama-3-8b')
  const hasLarge = models.some((m) => m.id === 'gpt-large-70b' || m.id === 'claude-3.5')

  if (signal.shortFact) {
    return {
      label: 'Eco (short prompt)',
      reason: 'Short/low-complexity prompt detected — use aggressive pruning and a small model for minimum carbon.',
      strategy: 'minimal',
      weights: { quality: 0.2, carbon: 0.35, energy: 0.15, cost: 0.1, latency: 0.15, resource: 0.05 },
      suggestedModel: hasTiny ? 'tinygpt' : null,
      maxTokens: 96,
      minQuality: 0.35,
    }
  }
  if (signal.level === 'high' || signal.codeLike || signal.reasoningLike) {
    return {
      label: 'Quality (complex prompt)',
      reason: `Higher complexity (${signal.level}${signal.codeLike ? ', code' : ''}${signal.reasoningLike ? ', reasoning' : ''}) — prioritize quality while keeping optimizations on.`,
      strategy: 'full',
      weights: { quality: 0.55, carbon: 0.1, energy: 0.05, cost: 0.05, latency: 0.15, resource: 0.1 },
      suggestedModel: hasLlama ? 'llama-3-8b' : null,
      maxTokens: 256,
      minQuality: 0.7,
    }
  }
  return {
    label: 'Balanced (medium prompt)',
    reason: 'Medium-complexity prompt — balance answer quality with carbon/energy savings.',
    strategy: 'auto',
    weights: { quality: 0.35, carbon: 0.25, energy: 0.1, cost: 0.1, latency: 0.1, resource: 0.1 },
    suggestedModel: null,
    maxTokens: 160,
    minQuality: 0.6,
  }
}

function configForMode(mode, signal, models) {
  if (mode === 'auto') return pickAutoConfig(signal, models)
  if (mode === 'eco') return {
    label: 'Eco',
    reason: 'Eco mode: minimize carbon and energy.',
    strategy: 'minimal',
    weights: { quality: 0.15, carbon: 0.4, energy: 0.15, cost: 0.1, latency: 0.15, resource: 0.05 },
    suggestedModel: models.some((m) => m.id === 'tinygpt') ? 'tinygpt' : null,
    maxTokens: 96,
    minQuality: 0.3,
  }
  if (mode === 'balanced') return {
    label: 'Balanced',
    reason: 'Balanced mode: trade off quality and sustainability.',
    strategy: 'auto',
    weights: { quality: 0.35, carbon: 0.25, energy: 0.1, cost: 0.1, latency: 0.1, resource: 0.1 },
    suggestedModel: null,
    maxTokens: 160,
    minQuality: 0.6,
  }
  if (mode === 'quality') return {
    label: 'Quality',
    reason: 'Quality mode: favor best response quality.',
    strategy: 'full',
    weights: { quality: 0.6, carbon: 0.1, energy: 0.05, cost: 0.05, latency: 0.1, resource: 0.1 },
    suggestedModel: null,
    maxTokens: 256,
    minQuality: 0.75,
  }
  return {
    label: 'Manual',
    reason: 'Manual mode: use the model you selected.',
    strategy: 'auto',
    weights: { quality: 0.35, carbon: 0.25, energy: 0.1, cost: 0.1, latency: 0.1, resource: 0.1 },
    suggestedModel: null,
    maxTokens: 160,
    minQuality: 0.6,
  }
}

function fmt(n, digits = 2) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '-'
  return Number(n).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
}
function fmtPct(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '-'
  const v = Number(n)
  const sign = v > 0 ? '+' : ''
  return `${sign}${v.toFixed(1)}%`
}
function fmtInt(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return '-'
  return Math.round(Number(n)).toLocaleString()
}

export default function App() {
  const [prompt, setPrompt] = useState('Explain how caching can reduce energy use in an LLM application.')
  const [mode, setMode] = useState('auto')
  const [autoSwitch, setAutoSwitch] = useState(true)
  const [models, setModels] = useState([])
  const [regions, setRegions] = useState([])
  const [region, setRegion] = useState('')
  const [manualModel, setManualModel] = useState('')
  const [maxTokens, setMaxTokens] = useState(160)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [baseline, setBaseline] = useState(null)
  const [health, setHealth] = useState(null)
  const [summary, setSummary] = useState(null)

  useEffect(() => {
    ;(async () => {
      try {
        const [h, m, r, s] = await Promise.all([
          api.health().catch(() => null),
          api.models().catch(() => ({ models: [] })),
          api.regions().catch(() => ({ regions: [], default_region: '' })),
          api.summary().catch(() => null),
        ])
        setHealth(h)
        setModels(m.models || [])
        setRegions(r.regions || [])
        setRegion(r.default_region || (r.regions && r.regions[0] && r.regions[0].code) || '')
        setSummary(s)
        if (m.models && m.models.length) setManualModel(m.models.find((x) => x.id === 'llama-3-8b')?.id || m.models[0].id)
      } catch (e) {
        // non-fatal; UI still works when backend comes up
        console.warn(e)
      }
    })()
  }, [])

  const signal = useMemo(() => analyzePromptLocally(prompt), [prompt])
  const activeConfig = useMemo(() => configForMode(mode, signal, models), [mode, signal, models])

  // The "autoswitch" decision: when autoSwitch is on (or mode is auto), we apply the chosen config.
  // In manual mode with autoswitch off, we honor manual picks.
  const effective = useMemo(() => {
    const useAuto = mode === 'auto' || (autoSwitch && mode !== 'manual')
    const cfg = useAuto ? activeConfig : configForMode(mode, signal, models)
    const model = mode === 'manual' ? (manualModel || null) : (useAuto ? null : cfg.suggestedModel)
    // For eco/auto we let backend router decide (model null) unless manual.
    // But we also expose the suggestion in the UI.
    return {
      ...cfg,
      useAuto,
      modelToSend: mode === 'manual' ? (manualModel || null) : null,
      suggestedModel: cfg.suggestedModel,
      maxTokens: mode === 'manual' ? maxTokens : cfg.maxTokens,
    }
  }, [mode, autoSwitch, activeConfig, signal, models, manualModel, maxTokens])

  async function run() {
    const text = prompt.trim()
    if (!text) { setError('Enter a prompt first.'); return }
    setLoading(true)
    setError('')
    setResult(null)
    setBaseline(null)
    try {
      const body = {
        prompt: text,
        model: effective.modelToSend,
        max_tokens: effective.maxTokens,
        use_pruning: true,
        use_context_compression: true,
        use_early_exit: true,
        use_lora: true,
        strategy: effective.strategy,
        region: region || null,
        weights: effective.weights,
        constraints: { min_quality: effective.minQuality },
        save_record: true,
      }
      const data = await api.generate(body)
      setResult(data)
      // also surface the baseline that the backend computed for comparison
      if (data && data.comparison && data.comparison.baseline) {
        setBaseline(data.comparison.baseline)
      }
      // refresh summary (best-effort)
      api.summary().then(setSummary).catch(() => {})
    } catch (e) {
      setError(e.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  async function runBaselineOnly() {
    const text = prompt.trim()
    if (!text) { setError('Enter a prompt first.'); return }
    setLoading(true)
    setError('')
    try {
      const data = await api.baseline({
        prompt: text,
        model: manualModel || 'llama-3-8b',
        max_tokens: effective.maxTokens,
        region: region || null,
        save_record: false,
      })
      setBaseline(data.metrics || data)
    } catch (e) {
      setError(e.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  const m = result?.result?.structured_metrics
  const delta = result?.comparison?.delta
  const decision = result?.decision
  const plan = result?.execution_plan
  const pi = result?.prompt_intelligence

  return (
    <div className="app">
      <div className="ambient ambient-a" />
      <div className="ambient ambient-b" />

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none">
              <path d="M12 3c-4.5 0-8 3.2-8 7.5 0 2.6 1.2 4.7 3.2 6.1V20l2.3-1.3c.8.2 1.6.3 2.5.3 4.5 0 8-3.2 8-7.5S16.5 3 12 3Z" stroke="currentColor" strokeWidth="1.4"/>
              <path d="M8 11.5c1.2-2.2 2.6-3.3 4-3.3s2.8 1.1 4 3.3c-1.2 2.2-2.6 3.3-4 3.3s-2.8-1.1-4-3.3Z" stroke="currentColor" strokeWidth="1.4"/>
              <circle cx="12" cy="11.5" r="1" fill="currentColor"/>
            </svg>
          </div>
          <div>
            <div className="brand-name">Green Model Advisor</div>
            <div className="brand-tag">Sustainable LLM inference middleware</div>
          </div>
        </div>
        <div className="topbar-right">
          <span className={`status-pill ${health ? 'ok' : 'muted'}`}>
            <span className="dot" />
            {health ? 'API connected' : 'API offline'}
          </span>
          <a className="ghost-link" href="/docs" target="_blank" rel="noreferrer">API docs</a>
        </div>
      </header>

      <main className="layout">
        <section className="panel compose">
          <div className="panel-head">
            <div>
              <p className="eyebrow">Try it</p>
              <h1>Run a prompt, <span className="accent">use less compute</span>.</h1>
              <p className="sub">The advisor analyzes your prompt, prunes tokens, picks a model/config, and measures carbon vs. an unoptimized baseline.</p>
            </div>
          </div>

          <div className="mode-row">
            {MODES.map((mo) => (
              <button
                key={mo.id}
                className={`mode-chip ${mode === mo.id ? 'active' : ''}`}
                onClick={() => setMode(mo.id)}
                title={mo.hint}
                type="button"
              >
                <span className="mode-label">{mo.label}</span>
                <span className="mode-hint">{mo.hint}</span>
              </button>
            ))}
          </div>

          <div className="composer">
            <label className="field-label" htmlFor="prompt">Prompt</label>
            <textarea
              id="prompt"
              className="prompt-input"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Ask something... e.g. 'Summarize this article' or 'Write a Python function to...'"
              rows={6}
            />
            <div className="composer-meta">
              <span>{signal.words} words · {signal.level} complexity · {signal.intent}</span>
              <span className="meta-right">autoswitch {autoSwitch ? 'on' : 'off'}</span>
            </div>
          </div>

          <div className="controls">
            <label className="toggle">
              <input type="checkbox" checked={autoSwitch} onChange={(e) => setAutoSwitch(e.target.checked)} />
              <span className="toggle-ui" />
              <span className="toggle-label">Auto-switch config <small>adapts strategy to the prompt</small></span>
            </label>

            <div className="control-grid">
              <label className="field">
                <span>Model {mode !== 'manual' && <em className="field-note">(router decides)</em>}</span>
                <select value={manualModel} onChange={(e) => setManualModel(e.target.value)} disabled={mode !== 'manual'}>
                  <option value="">Auto (router picks)</option>
                  {models.map((mm) => (
                    <option key={mm.id} value={mm.id}>{mm.id} · {mm.backend}</option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Grid region</span>
                <select value={region} onChange={(e) => setRegion(e.target.value)}>
                  {regions.map((r) => (
                    <option key={r.code} value={r.code}>{r.code} ({r.grid_intensity_kgco2_per_kwh} kg/kWh)</option>
                  ))}
                  {!regions.length && <option value="IND">IND</option>}
                </select>
              </label>
              <label className="field">
                <span>Max tokens</span>
                <input type="number" min="16" max="1024" value={mode === 'manual' ? maxTokens : effective.maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))} disabled={mode !== 'manual'} />
              </label>
            </div>
          </div>

          <div className="autoswitch-card">
            <div className="autoswitch-head">
              <span className="autoswitch-badge">
                <span className="pulse" />
                {effective.useAuto ? 'Autoswitch active' : 'Fixed config'}
              </span>
              <span className="autoswitch-plan">{effective.label}</span>
            </div>
            <p className="autoswitch-reason">{effective.reason}</p>
            <div className="autoswitch-details">
              <span className="pill">strategy: <strong>{effective.strategy}</strong></span>
              <span className="pill">max tokens: <strong>{effective.maxTokens}</strong></span>
              <span className="pill">suggested: <strong>{effective.suggestedModel || 'router choice'}</strong></span>
              <span className="pill">quality floor: <strong>{effective.minQuality}</strong></span>
            </div>
          </div>

          {error && <div className="error-banner" role="alert">{error}</div>}

          <div className="actions">
            <button className="btn-primary" onClick={run} disabled={loading}>
              {loading ? <><span className="spinner" />Running…</> : 'Run optimized'}
            </button>
            <button className="btn-secondary" onClick={runBaselineOnly} disabled={loading}>
              Run baseline only
            </button>
            <p className="action-note">Optimized run includes a baseline comparison automatically.</p>
          </div>
        </section>

        <section className="panel results">
          <div className="panel-head row">
            <div>
              <p className="eyebrow">Result</p>
              <h2>Response &amp; impact</h2>
            </div>
            {m && <span className="model-badge">model: {plan?.model || m.model || '—'}</span>}
          </div>

          {!result && !baseline && (
            <div className="empty">
              <div className="empty-icon">🌱</div>
              <p className="empty-title">No run yet</p>
              <p className="empty-text">Run a prompt to see the optimized response, carbon/energy metrics, and how much compute was saved vs. baseline.</p>
            </div>
          )}

          {result && (
            <>
              <div className="response-card">
                <div className="card-label">Model response</div>
                <div className="response-text">{result.result?.response || '(no response)'}</div>
              </div>

              <div className="metrics-grid">
                <MetricCard label="Carbon" value={`${fmt((m?.carbon_g ?? 0), 3)} g`} sub={`grid: ${m?.grid_region || '-'}`} tone="green"
                  delta={delta ? { value: delta.carbon_change_pct, invert: true } : null} />
                <MetricCard label="Energy" value={`${fmt((m?.energy_kwh ?? 0) * 1000, 4)} Wh`} sub="estimated" tone="teal"
                  delta={delta ? { value: delta.energy_change_pct, invert: true } : null} />
                <MetricCard label="Latency" value={`${fmt(m?.latency_ms, 0)} ms`} sub="end-to-end" tone="amber"
                  delta={delta ? { value: delta.latency_change_pct, invert: true } : null} />
                <MetricCard label="Tokens in" value={fmtInt(m?.tokens_in)} sub={`saved ${fmtInt(m?.tokens_saved)} (${fmt((m?.token_reduction_ratio||0)*100,1)}%)`} tone="slate"
                  delta={delta ? { value: -Math.abs(delta.token_reduction_pct || 0), invert: true, label: `${fmt(delta.token_reduction_pct,1)}% fewer` } : null} />
              </div>

              <div className="compare-card">
                <div className="card-label">Optimized vs. baseline</div>
                <div className="compare-grid">
                  <CompareRow label="Tokens in" opt={fmtInt(m?.tokens_in)} base={fmtInt(baseline?.tokens_in)} delta={delta?.token_reduction_pct} deltaLabel="reduction" goodWhen="up" />
                  <CompareRow label="Carbon (g)" opt={fmt(m?.carbon_g, 4)} base={fmt(baseline?.carbon_g, 4)} delta={delta ? -delta.carbon_change_pct : null} deltaLabel="saved" goodWhen="up" />
                  <CompareRow label="Energy (Wh)" opt={fmt((m?.energy_kwh||0)*1000, 4)} base={fmt((baseline?.energy_kwh||0)*1000, 4)} delta={delta ? -delta.energy_change_pct : null} deltaLabel="saved" goodWhen="up" />
                  <CompareRow label="Latency (ms)" opt={fmt(m?.latency_ms,0)} base={fmt(baseline?.latency_ms,0)} delta={delta ? -delta.latency_change_pct : null} deltaLabel="faster" goodWhen="up" />
                  <CompareRow label="Cost (USD)" opt={fmt(m?.cost_usd, 6)} base={fmt(baseline?.cost_usd, 6)} delta={delta ? -delta.cost_change_pct : null} deltaLabel="saved" goodWhen="up" />
                  <CompareRow label="Quality" opt={fmt(m?.quality_score, 3)} base={fmt(baseline?.quality_score, 3)} delta={null} goodWhen="up" />
                </div>
              </div>

              <div className="explain-card">
                <div className="card-label">Why this config</div>
                <div className="explain-top">
                  <span className="explain-model">{decision?.selected?.model || plan?.model}</span>
                  <span className="explain-score">score {fmt(decision?.selected?.score, 3)}</span>
                  {plan?.adapter && <span className="pill">adapter: {plan.adapter}</span>}
                  {plan?.layers_to_run && <span className="pill">layers: {plan.layers_to_run}/{plan.layers_total}</span>}
                </div>
                <ul className="reasons">
                  {(decision?.explanation?.reasons || []).slice(0, 6).map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                  {(!decision?.explanation?.reasons || decision.explanation.reasons.length === 0) && (
                    <li>Router selected the best quality/carbon/latency tradeoff for this prompt.</li>
                  )}
                </ul>
                {pi && (
                  <div className="pi-row">
                    <span className="pill">intent: {pi.intent}</span>
                    <span className="pill">domain: {pi.top_domain}</span>
                    <span className="pill">complexity: {pi.complexity_level} ({fmt(pi.complexity,2)})</span>
                  </div>
                )}
              </div>
            </>
          )}

          {!result && baseline && (
            <div className="compare-card">
              <div className="card-label">Baseline run (unoptimized)</div>
              <div className="compare-grid">
                <CompareRow label="Model" opt="-" base={baseline.model || '-'} />
                <CompareRow label="Tokens in" opt="-" base={fmtInt(baseline.tokens_in)} />
                <CompareRow label="Carbon (g)" opt="-" base={fmt(baseline.carbon_g, 4)} />
                <CompareRow label="Energy (Wh)" opt="-" base={fmt((baseline.energy_kwh||0)*1000, 4)} />
                <CompareRow label="Latency (ms)" opt="-" base={fmt(baseline.latency_ms,0)} />
                <CompareRow label="Quality" opt="-" base={fmt(baseline.quality_score, 3)} />
              </div>
            </div>
          )}
        </section>
      </main>

      <section className="panel summary-strip">
        <div className="panel-head row">
          <div>
            <p className="eyebrow">Session analytics</p>
            <h2>Cumulative impact</h2>
          </div>
          <span className="muted-small">from stored runs</span>
        </div>
        <div className="summary-grid">
          <SummaryStat label="Requests" value={fmtInt(summary?.totals?.requests ?? 0)} />
          <SummaryStat label="Tokens saved" value={fmtInt(summary?.totals?.tokens_saved ?? 0)} />
          <SummaryStat label="Energy saved" value={`${fmt((summary?.totals?.energy_saved_kwh ?? 0) * 1000, 3)} Wh`} />
          <SummaryStat label="Carbon saved" value={`${fmt((summary?.totals?.carbon_saved_g ?? 0), 3)} g`} />
          <SummaryStat label="Avg latency" value={`${fmt(summary?.totals?.avg_latency_ms ?? 0, 0)} ms`} />
          <SummaryStat label="Avg quality" value={fmt(summary?.totals?.avg_quality ?? 0, 3)} />
        </div>
      </section>

      <footer className="footer">
        <span>Green Model Advisor — measure, don’t guess.</span>
        <span className="footer-muted">Runs locally against your FastAPI backend.</span>
      </footer>
    </div>
  )
}

function MetricCard({ label, value, sub, delta, tone }) {
  const deltaGood = delta ? (delta.invert ? delta.value <= 0 : delta.value >= 0) : null
  const deltaText = delta ? (delta.label || fmtPct(delta.value)) : null
  return (
    <div className={`metric-card tone-${tone}`}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-sub">
        {deltaText && <span className={`delta ${deltaGood ? 'good' : 'bad'}`}>{deltaText}</span>}
        <span className="muted">{sub}</span>
      </div>
    </div>
  )
}

function CompareRow({ label, opt, base, delta, deltaLabel, goodWhen }) {
  let deltaEl = null
  if (delta !== null && delta !== undefined && !Number.isNaN(Number(delta))) {
    const v = Number(delta)
    const good = goodWhen === 'up' ? v >= 0 : v <= 0
    deltaEl = <span className={`delta ${good ? 'good' : 'bad'}`}>{v > 0 ? '+' : ''}{fmt(v,1)}% {deltaLabel || ''}</span>
  }
  return (
    <div className="compare-row">
      <span className="compare-label">{label}</span>
      <span className="compare-opt">{opt}</span>
      <span className="compare-base">{base}</span>
      <span className="compare-delta">{deltaEl || <span className="muted">—</span>}</span>
    </div>
  )
}

function SummaryStat({ label, value }) {
  return (
    <div className="summary-stat">
      <div className="summary-value">{value}</div>
      <div className="summary-label">{label}</div>
    </div>
  )
}
