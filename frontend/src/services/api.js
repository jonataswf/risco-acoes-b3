// Cliente da API. Em dev e prod usa o prefixo /api (proxy do Vite / nginx).
const BASE = import.meta.env.VITE_API_URL || '/api'

async function get(path) {
  const r = await fetch(`${BASE}${path}`)
  if (!r.ok) throw new Error(`Erro ${r.status}`)
  return r.json()
}
async function post(path, body) {
  const r = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!r.ok) throw new Error(`Erro ${r.status}`)
  return r.json()
}

export const api = {
  resumoModelo: () => get('/modelo'),
  listarAcoes: (classe) => get(`/acoes${classe ? `?classe=${classe}` : ''}`),
  classificar: (indicadores) => post('/classificar', indicadores),
}
