import { useState } from 'react'
import { api } from '../services/api'

const CAMPOS = [
  ['div_liq_ebit', 'Dívida Líq./EBIT'], ['liq_corrente', 'Liquidez Corrente'],
  ['roe', 'ROE (%)'], ['roic', 'ROIC (%)'], ['margem_liquida', 'Margem Líquida (%)'],
  ['margem_ebit', 'Margem EBIT (%)'], ['pl', 'P/L'], ['pvp', 'P/VP'],
  ['dy', 'Dividend Yield (%)'], ['roa', 'ROA (%)'], ['liq_media_diaria', 'Liq. Média Diária'],
]
const BG = { Baixo: 'var(--baixo-bg)', Medio: 'var(--medio-bg)', Alto: 'var(--alto-bg)' }
const FG = { Baixo: 'var(--baixo)', Medio: 'var(--medio)', Alto: 'var(--alto)' }

export default function Classificador() {
  const [vals, setVals] = useState({})
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)

  const set = (k, v) => setVals((s) => ({ ...s, [k]: v === '' ? undefined : Number(v) }))
  const enviar = async (e) => {
    e.preventDefault(); setBusy(true)
    try { setRes(await api.classificar(vals)) } catch { setRes(null) } finally { setBusy(false) }
  }

  return (
    <div className="card">
      <h3>Classificar uma ação</h3>
      <div className="muted">Preencha os indicadores. Campos vazios usam a mediana da base.</div>
      <form onSubmit={enviar}>
        {CAMPOS.map(([k, label]) => (
          <div className="field" key={k}>
            <label>{label}</label>
            <input type="number" step="any" value={vals[k] ?? ''} onChange={(e) => set(k, e.target.value)} />
          </div>
        ))}
        <button className="btn" disabled={busy}>{busy ? 'Classificando…' : 'Classificar'}</button>
      </form>
      {res && (
        <div className="result" style={{ background: BG[res.classe_risco] }}>
          <div className="muted">Classe prevista</div>
          <div style={{ fontSize: 24, fontWeight: 800, color: FG[res.classe_risco] }}>{res.classe_risco} risco</div>
          <div className="muted">confiança {(res.confianca * 100).toFixed(1)}%</div>
        </div>
      )}
    </div>
  )
}
