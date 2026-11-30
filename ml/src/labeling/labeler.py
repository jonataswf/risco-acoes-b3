"""Rotulacao: aplica a pontuacao composta -> Baixo / Medio / Alto.

Cada indicador pontua 0/1/2 conforme a faixa, multiplicado pelo peso.
Soma de 0 a 18 -> classe pelos cortes. Tudo vem do thresholds.yaml.
"""
import numpy as np
import pandas as pd


def _pts_menor(v, p0, p1):           # menor = melhor
    return 0 if v <= p0 else (1 if v <= p1 else 2)


def _pts_maior(v, p0, p1):           # maior = melhor
    return 0 if v >= p0 else (1 if v >= p1 else 2)


def rotular(df: pd.DataFrame, cfg: dict):
    col = cfg["colunas"]
    rot = cfg["rotulacao"]
    inds = rot["indicadores"]

    # exige que os indicadores do rotulo estejam presentes
    label_cols = [col[k] for k in inds]
    mask = df[label_cols].notna().all(axis=1)
    base = df[mask].copy().reset_index(drop=True)

    score = np.zeros(len(base), dtype=int)
    for nome, spec in inds.items():
        serie = base[col[nome]].astype(float)
        peso = spec["peso"]
        fa = spec["faixas"]
        pts = np.empty(len(base), dtype=int)
        for i, v in enumerate(serie):
            if spec["direcao"] == "menor_melhor":
                if spec.get("trata_negativo_caixa") and v < 0:
                    me = base[col["margem_ebit"]].iloc[i]
                    # negativo com EBIT < 0 e ruim; com EBIT > 0 e caixa liquido
                    pts[i] = 2 if (pd.notna(me) and me < 0) else 0
                else:
                    pts[i] = _pts_menor(v, fa["p0_ate"], fa["p1_ate"])
            else:
                pts[i] = _pts_maior(v, fa["p0_desde"], fa["p1_desde"])
        base[f"pts_{nome}"] = pts
        score += pts * peso

    cortes = rot["cortes"]
    base["score_risco"] = score

    def classe(s):
        if s <= cortes["baixo_ate"]:
            return "Baixo"
        return "Medio" if s <= cortes["medio_ate"] else "Alto"

    base["classe_risco"] = base["score_risco"].map(classe)
    return base
