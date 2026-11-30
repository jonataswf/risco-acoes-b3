"""Testes da rotulacao: empresas extremas devem cair nas classes esperadas."""
import pandas as pd
from src.config import load_config
from src.labeling.labeler import rotular


def _linha(div, liq, roe, roic, ml, me=10.0):
    cfg = load_config()
    c = cfg["colunas"]
    return cfg, pd.DataFrame([{c["ticker"]: "TEST", c["div_liq_ebit"]: div,
        c["liq_corrente"]: liq, c["roe"]: roe, c["roic"]: roic,
        c["margem_liquida"]: ml, c["margem_ebit"]: me}])


def test_empresa_solida_baixo():
    cfg, df = _linha(1.0, 2.0, 20, 15, 18)
    assert rotular(df, cfg)["classe_risco"].iloc[0] == "Baixo"


def test_empresa_arriscada_alto():
    cfg, df = _linha(6.0, 0.7, 2, 3, -4, me=-5.0)
    assert rotular(df, cfg)["classe_risco"].iloc[0] == "Alto"


def test_caixa_liquido_nao_penaliza():
    # Div.Liq/EBIT negativa com EBIT positivo = caixa liquido -> 0 pts nessa dimensao
    cfg, df = _linha(-0.5, 2.0, 20, 15, 18, me=20.0)
    assert rotular(df, cfg)["classe_risco"].iloc[0] == "Baixo"
