export default function ResumoModelo({ resumo }) {
  const acc = resumo.metricas_cv[resumo.melhor_modelo].accuracy[0]
  const dist = resumo.distribuicao
  const imp = Object.entries(resumo.feature_importance).slice(0, 8)
  const maxImp = Math.max(...imp.map(([, v]) => v))
  const cm = resumo.matriz_confusao
  const modelos = Object.entries(resumo.metricas_cv)

  return (
    <>
      <div className="grid cards">
        <div className="card"><h3>Melhor modelo</h3><div className="kpi">{resumo.melhor_modelo}</div></div>
        <div className="card"><h3>Acurácia (k-fold)</h3><div className="kpi">{(acc * 100).toFixed(1)}<small>%</small></div></div>
        <div className="card"><h3>Ações classificadas</h3><div className="kpi">{resumo.n_rotulaveis}</div></div>
        <div className="card"><h3>Distribuição</h3>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
            <span className="badge b-Baixo">Baixo {dist.Baixo}</span>
            <span className="badge b-Medio">Médio {dist.Medio}</span>
            <span className="badge b-Alto">Alto {dist.Alto}</span>
          </div>
        </div>
      </div>

      <div className="cols">
        <div className="card">
          <h3>Importância dos indicadores (Random Forest)</h3>
          {imp.map(([nome, v]) => (
            <div className="bar-row" key={nome}>
              <span>{nome}</span>
              <div className="bar-bg"><div className="bar" style={{ width: `${(v / maxImp) * 100}%` }} /></div>
              <span className="num">{(v * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
        <div className="card">
          <h3>Comparação dos modelos (acurácia k-fold)</h3>
          {modelos.map(([n, m]) => (
            <div className="bar-row" key={n}>
              <span>{n}</span>
              <div className="bar-bg"><div className="bar" style={{ width: `${m.accuracy[0] * 100}%` }} /></div>
              <span className="num">{(m.accuracy[0] * 100).toFixed(0)}%</span>
            </div>
          ))}
          <h3 style={{ marginTop: 16 }}>Matriz de confusão</h3>
          <table className="cm">
            <thead><tr><th></th>{cm.labels.map((l) => <th key={l}>{l}</th>)}</tr></thead>
            <tbody>
              {cm.matriz.map((row, i) => (
                <tr key={i}><th>{cm.labels[i]}</th>
                  {row.map((v, j) => (
                    <td key={j} style={{ background: i === j ? '#e4f6ec' : '#fff', fontWeight: i === j ? 700 : 400 }}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="muted">Linhas = real · Colunas = previsto (validação cruzada)</div>
        </div>
      </div>
    </>
  )
}
