"""Camada de dados: carrega e limpa o CSV do Status Invest (formato BR)."""
import pandas as pd
from ..config import PROJECT_DIR


def carregar_csv(cfg: dict) -> pd.DataFrame:
    d = cfg["dados"]
    caminho = PROJECT_DIR / d["arquivo_csv"]
    df = pd.read_csv(caminho, sep=d["separador"], decimal=d["decimal"],
                     thousands=d["milhar"])
    df.columns = [c.strip() for c in df.columns]          # remove espacos dos cabecalhos
    ticker = cfg["colunas"]["ticker"]
    if d.get("remover_tickers"):
        df = df[~df[ticker].isin(d["remover_tickers"])]
    return df.reset_index(drop=True)
