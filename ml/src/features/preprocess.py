"""Features: seleciona os indicadores e, opcionalmente, imputa e winsoriza.

Na avaliacao (validacao cruzada) os dados saem brutos (preprocessar=False) e o
tratamento acontece dentro do Pipeline, ajustado so no treino de cada particao.
No ajuste do modelo final (base completa) o tratamento e aplicado aqui mesmo.
"""
import pandas as pd


def montar_features(base: pd.DataFrame, cfg: dict, preprocessar: bool = True):
    col = cfg["colunas"]
    f = cfg["features"]
    nomes = list(f["colunas"])

    # teste de robustez: remove do X os 5 indicadores que definem o rotulo
    if f.get("excluir_indicadores_do_rotulo"):
        rotulo = set(cfg["rotulacao"]["indicadores"].keys())
        nomes = [n for n in nomes if n not in rotulo]

    X = base[[col[n] for n in nomes]].astype(float).copy()
    X.columns = nomes

    if preprocessar:
        # imputacao: valores ausentes recebem a mediana de cada indicador
        if f.get("imputacao", "mediana") == "mediana":
            X = X.fillna(X.median(numeric_only=True))
        # winsorizacao: valores extremos limitados aos percentis 1% e 99%
        if f.get("winsorizar"):
            lo, hi = f["winsor_limites"]
            for c in X.columns:
                ql, qh = X[c].quantile(lo), X[c].quantile(hi)
                X[c] = X[c].clip(ql, qh)

    y = base["classe_risco"].to_numpy()
    return X, y, nomes
