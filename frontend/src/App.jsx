import { useEffect, useState } from 'react'
import { api } from './services/api'
import ResumoModelo from './components/ResumoModelo'
import TabelaAcoes from './components/TabelaAcoes'
import Classificador from './components/Classificador'

export default function App() {
  const [resumo, setResumo] = useState(null)
  const [erro, setErro] = useState(null)

  useEffect(() => {
    api.resumoModelo().then(setResumo).catch((e) => setErro(e.message))
  }, [])

  if (erro)
    return <div className="app"><div className="loading">
      Não foi possível conectar à API ({erro}).<br />Verifique se o backend está em execução.
    </div></div>
  if (!resumo) return <div className="app"><div className="loading">Carregando…</div></div>

  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>Classificação de Risco de Ações da B3</h1>
          <div className="sub">Apoio à decisão do investidor pessoa física · modelo {resumo.melhor_modelo}</div>
        </div>
        <div className="sub">Janela: {resumo.janela_temporal}</div>
      </header>
      <ResumoModelo resumo={resumo} />
      <div className="cols">
        <TabelaAcoes concordancia={resumo.concordancia} />
        <Classificador />
      </div>
      <div className="foot">
        TCC — MBA Engenharia de Software (USP/ESALQ) · dados: Status Invest · {resumo.n_rotulaveis} ações classificadas
      </div>
    </div>
  )
}
