import { useEffect, useState, useMemo } from 'react'
import { api } from '../services/api'

const CLASSES = ['Todas', 'Baixo', 'Medio', 'Alto']
const f = (v, d = 2) => (v == null ? '—' : Number(v).toFixed(d))
const fInt = (v) => (v == null ? '—' : Math.round(Number(v)).toLocaleString('pt-BR'))

const COLS = [
  ['div_liq_ebit', 'D.Líq/EBIT', 2], ['liq_corrente', 'Liq.Cor.', 2],
  ['roe', 'ROE', 1], ['roic', 'ROIC', 1], ['margem_liquida', 'M.Líq', 1],
  ['margem_ebit', 'M.EBIT', 1], ['pl', 'P/L', 1], ['pvp', 'P/VP', 2],
  ['dy', 'DY', 1], ['roa', 'ROA', 1],
]

export default function TabelaAcoes({ concordancia }) {
  const [acoes, setAcoes] = useState([])
  const [filtro, setFiltro] = useState('Todas')
  const [busca, setBusca] = useState('')

  useEffect(() => {
    api.listarAcoes(filtro === 'Todas' ? null : filtro).then(setAcoes).catch(() => setAcoes([]))
  }, [filtro])

  const lista = useMemo(() => {
    const q = busca.trim().toUpperCase()
    return q ? acoes.filter((a) => a.ticker.toUpperCase().includes(q)) : acoes
  }, [acoes, busca])

  return (
    <div className="card">
      <div className="tabela-head">
        <h3>Ações classificadas ({lista.length})</h3>
        <input className="search" placeholder="Buscar ticker… (ex.: PETR4)"
          value={busca} onChange={(e) => setBusca(e.target.value)} />
      </div>
      <div className="filters">
        {CLASSES.map((c) => (
          <button key={c} className={filtro === c ? 'active' : ''} onClick={() => setFiltro(c)}>{c}</button>
        ))}
      </div>
      <div className="tablewrap">
        <table>
          <thead><tr>
            <th>Ticker</th><th>Regra</th><th>Modelo</th><th className="num">Score</th>
            {COLS.map(([k, label]) => <th key={k} className="num">{label}</th>)}
            <th className="num">Liq.Méd.</th>
          </tr></thead>
          <tbody>
            {lista.map((a) => {
              const diverge = a.classe_modelo && a.classe_modelo !== a.classe_risco
              return (
                <tr key={a.ticker}>
                  <td><strong>{a.ticker}</strong></td>
                  <td><span className={`badge b-${a.classe_risco}`}>{a.classe_risco}</span></td>
                  <td>
                    {a.classe_modelo
                      ? <span className={`badge b-${a.classe_modelo}`}>{a.classe_modelo}</span>
                      : '—'}
                    {diverge && <span className="diverge" title="modelo divergiu da regra"> ≠</span>}
                  </td>
                  <td className="num">{a.score_risco}</td>
                  {COLS.map(([k, , d]) => <td key={k} className="num">{f(a[k], d)}</td>)}
                  <td className="num">{fInt(a.liq_media_diaria)}</td>
                </tr>
              )
            })}
            {lista.length === 0 && (
              <tr><td colSpan={15} className="muted" style={{ textAlign: 'center', padding: 20 }}>
                Nenhuma ação encontrada.</td></tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="muted" style={{ marginTop: 8 }}>
        <strong>Regra</strong> = critérios de rotulação · <strong>Modelo</strong> = previsão do Random Forest (validação cruzada).
        {concordancia != null && ` Concordam em ${(concordancia * 100).toFixed(1)}% das ações;`} divergências marcadas com ≠.
      </div>
    </div>
  )
}
