"""Servico que carrega o modelo treinado e responde as consultas da API."""
import json
import math
import joblib
import pandas as pd

from app.core.config import MODEL_DIR, PROCESSED_DIR


def _limpa(v):
    """Converte NaN/inf em None para serializar em JSON."""
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


class ModelService:
    def __init__(self):
        self.modelo = joblib.load(MODEL_DIR / "model.joblib")
        with open(MODEL_DIR / "metadata.json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.features = self.meta["features"]
        self.classes = self.meta["classes"]
        self.medianas = self.meta["feature_medianas"]
        self.colunas = self.meta["colunas"]            # logico -> coluna do CSV
        self._carregar_acoes()

    def _carregar_acoes(self):
        caminho = PROCESSED_DIR / "acoes_rotuladas.csv"
        self.acoes = []
        if not caminho.exists():
            return
        df = pd.read_csv(caminho)
        tcol = self.colunas["ticker"]
        # nomes logicos dos 11 indicadores presentes no metadata de features
        todos = list(self.colunas.keys())
        for _, r in df.iterrows():
            reg = {"ticker": r[tcol],
                   "classe_risco": r["classe_risco"],
                   "classe_modelo": (r["classe_modelo"] if "classe_modelo" in df.columns
                                     and pd.notna(r["classe_modelo"]) else None),
                   "score_risco": int(r["score_risco"])}
            for nome in todos:
                if nome == "ticker":
                    continue
                csvcol = self.colunas[nome]
                reg[nome] = _limpa(float(r[csvcol])) if csvcol in df.columns and pd.notna(r[csvcol]) else None
            self.acoes.append(reg)

    # ---------- consultas ----------
    def health(self):
        return {"status": "ok", "modelo": self.meta["melhor_modelo"],
                "n_acoes": len(self.acoes), "classes": self.classes}

    def listar_acoes(self, classe=None, limit=None):
        dados = self.acoes
        if classe:
            dados = [a for a in dados if a["classe_risco"].lower() == classe.lower()]
        if limit:
            dados = dados[:limit]
        return dados

    def obter_acao(self, ticker):
        for a in self.acoes:
            if a["ticker"].upper() == ticker.upper():
                return a
        return None

    def classificar(self, indicadores: dict):
        # monta os valores na ordem das features, imputando ausentes pela mediana
        valores = {n: float(indicadores.get(n) if indicadores.get(n) is not None
                            else self.medianas[n]) for n in self.features}
        X = pd.DataFrame([valores], columns=self.features)   # DataFrame nomeado evita warning do sklearn
        pred = self.modelo.predict(X)[0]
        proba = self.modelo.predict_proba(X)[0]
        probs = {c: round(float(p), 4) for c, p in zip(self.modelo.classes_, proba)}
        return {"classe_risco": str(pred),
                "confianca": round(float(max(proba)), 4),
                "probabilidades": probs,
                "indicadores_usados": valores}

    def resumo_modelo(self):
        return {
            "melhor_modelo": self.meta["melhor_modelo"],
            "n_rotulaveis": self.meta["n_rotulaveis"],
            "distribuicao": self.meta["distribuicao"],
            "metricas_cv": self.meta["metricas_cv"],
            "feature_importance": self.meta["feature_importance_rf"],
            "matriz_confusao": self.meta["matriz_confusao"],
            "robustez": self.meta["robustez_sem_indicadores_do_rotulo"],
            "janela_temporal": self.meta["janela_temporal"],
            "concordancia": self.meta.get("concordancia_modelo_regra"),
        }
