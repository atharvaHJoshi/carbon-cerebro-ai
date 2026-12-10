const BASE = import.meta.env.VITE_API_BASE || ''

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  const text = await res.text()
  let data
  try { data = text ? JSON.parse(text) : null } catch { data = text }
  if (!res.ok) {
    const msg = (data && data.detail) || res.statusText || 'Request failed'
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return data
}

export const api = {
  health: () => request('/health'),
  models: () => request('/api/models'),
  adapters: () => request('/api/adapters'),
  regions: () => request('/api/regions'),
  summary: () => request('/api/analytics/summary'),
  generate: (body) => request('/api/generate', { method: 'POST', body: JSON.stringify(body) }),
  baseline: (body) => request('/api/generate/baseline', { method: 'POST', body: JSON.stringify(body) }),
}
