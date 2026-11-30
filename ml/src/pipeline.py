"""Pipeline de ponta a ponta: dados -> rotulo -> features -> treino -> avaliacao.

Uso:  python -m src.pipeline
Gera: data/processed/acoes_rotuladas.csv e ml/artifacts/ (modelo, metadata, graficos).

Protocolo de avaliacao: validacao cruzada estratificada (k=10). A imputacao e a
winsorizacao ficam dentro do Pipeline e sao ajustadas somente no treino de cada
particao. O modelo final, servido pela API, e ajustado na base completa.
"""
import json
import copy
import joblib
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from .config import load_config, ML_DIR, PROJECT_DIR
from .data.loader import carregar_csv
from .labeling.labeler import rotular
from .features.preprocess import montar_features
from .models.train import construir_modelos, avaliar_cv
from .evaluation.evaluate import matriz_confusao, importancia, grafico_comparativo


def _round(res):
    return {n: {k: [round(v[0], 4), round(v[1], 4)] for k, v in m.items()}
            for n, m in res.items()}


def main():
    cfg = load_config()
    art = ML_DIR / "artifacts"
    plots = art / "plots"
    proc = PROJECT_DIR / "data" / "processed"
    for p in (art, plots, proc):
        p.mkdir(parents=True, exist_ok=True)

    # 1) dados + rotulacao
    df = carregar_csv(cfg)
    base = rotular(df, cfg)
    dist = base["classe_risco"].value_counts().to_dict()
    print(f"Acoes no CSV: {len(df)} | rotulaveis: {len(base)} | "
          f"excluidas (dado ausente): {len(df) - len(base)}")
    print("Distribuicao das classes:", dist)

    # 2) atributos: brutos (com ausentes) para a validacao e tratados para o modelo final
    X_bruto, y, nomes = montar_features(base, cfg, preprocessar=False)
    X, _, _ = montar_features(base, cfg, preprocessar=True)

    # 3) validacao cruzada sem vazamento (pre-processamento dentro do Pipeline)
    resultados = avaliar_cv(construir_modelos(cfg, com_preprocessamento=True),
                            X_bruto, y, cfg)
    print("\n== Validacao cruzada (media) ==")
    for n, m in resultados.items():
        print(f"  {n:14s} acc={m['accuracy'][0]:.3f}  f1_macro={m['f1_macro'][0]:.3f}")
    melhor = max(resultados,
                 key=lambda n: resultados[n][cfg["treino"]["metrica_selecao"]][0])
    print("Melhor modelo:", melhor)

    # previsao fora da particao (out-of-fold) de cada acao: modelo vs regra
    skf = StratifiedKFold(n_splits=cfg["treino"]["k_fold"], shuffle=True,
                          random_state=cfg["treino"]["random_state"])
    oof = cross_val_predict(construir_modelos(cfg, True)[melhor], X_bruto, y, cv=skf)
    base["classe_modelo"] = oof
    concordancia = float((oof == y).mean())
    base.to_csv(proc / "acoes_rotuladas.csv", index=False, encoding="utf-8")
    print(f"Concordancia modelo vs regra (OOF): {concordancia:.3f}")

    # 4) modelo final: ajustado na base completa e serializado para a API
    melhor_mod = construir_modelos(cfg)[melhor]
    melhor_mod.fit(X, y)
    joblib.dump(melhor_mod, art / "model.joblib")

    # 5) avaliacao detalhada
    cm, rep = matriz_confusao(construir_modelos(cfg, True)[melhor], X_bruto, y, cfg,
                              plots / "matriz_confusao.png")
    grafico_comparativo(resultados, plots / "comparacao_modelos.png")
    rf = construir_modelos(cfg)["Random Forest"]
    rf.fit(X, y)
    imp = importancia(rf, nomes, plots / "importancia_indicadores.png")

    # 6) robustez: sem os 5 indicadores que definem o rotulo
    cfg2 = copy.deepcopy(cfg)
    cfg2["features"]["excluir_indicadores_do_rotulo"] = True
    Xr, yr, nomesr = montar_features(base, cfg2, preprocessar=False)
    resr = avaliar_cv(construir_modelos(cfg2, True), Xr, yr, cfg2)
    print("\n== Robustez (sem indicadores do rotulo) ==")
    for n, m in resr.items():
        print(f"  {n:14s} acc={m['accuracy'][0]:.3f}  f1_macro={m['f1_macro'][0]:.3f}")

    # 7) metadata (consumido pela API e pelo dashboard)
    metadata = {
        "melhor_modelo": melhor,
        "features": nomes,
        "classes": ["Baixo", "Medio", "Alto"],
        "n_acoes_csv": int(len(df)),
        "n_rotulaveis": int(len(base)),
        "distribuicao": dist,
        "protocolo_avaliacao": ("validacao cruzada estratificada k=10; imputacao e "
                                "winsorizacao ajustadas so no treino de cada particao"),
        "hiperparametros": cfg["treino"]["modelos"],
        "metricas_cv": _round(resultados),
        "matriz_confusao": {"labels": ["Baixo", "Medio", "Alto"], "matriz": cm},
        "classification_report": rep,
        "feature_importance_rf": imp,
        "colunas": cfg["colunas"],
        "feature_medianas": {n: float(X[n].median()) for n in nomes},
        "robustez_sem_indicadores_do_rotulo": {
            "features": nomesr, "metricas_cv": _round(resr)},
        "config_rotulacao": cfg["rotulacao"],
        "janela_temporal": cfg["dados"]["janela_temporal"],
        "concordancia_modelo_regra": round(concordancia, 4),
    }
    with open(art / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("\nArtefatos salvos em", art)


if __name__ == "__main__":
    main()
