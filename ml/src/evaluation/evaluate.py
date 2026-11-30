"""Avaliacao: matriz de confusao, importancia dos indicadores e graficos."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

CLASSES = ["Baixo", "Medio", "Alto"]


def matriz_confusao(modelo, X, y, cfg, caminho):
    t = cfg["treino"]
    skf = StratifiedKFold(n_splits=t["k_fold"], shuffle=True,
                          random_state=t["random_state"])
    y_pred = cross_val_predict(modelo, X, y, cv=skf)          # previsoes out-of-fold (honestas)
    cm = confusion_matrix(y, y_pred, labels=CLASSES)
    rep = classification_report(y, y_pred, labels=CLASSES,
                                output_dict=True, zero_division=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Previsto"); ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusao (validacao cruzada)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(caminho, dpi=130); plt.close(fig)
    return cm.tolist(), rep


def importancia(modelo_rf, nomes, caminho):
    imp = modelo_rf.feature_importances_
    ordem = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([nomes[i] for i in ordem], [imp[i] for i in ordem], color="#2E75B6")
    ax.set_title("Importancia dos indicadores (Random Forest)")
    fig.tight_layout(); fig.savefig(caminho, dpi=130); plt.close(fig)
    return {nomes[i]: float(imp[i]) for i in ordem[::-1]}


def grafico_comparativo(resultados, caminho):
    nomes = list(resultados.keys())
    metr = ["accuracy", "f1_macro"]
    x = np.arange(len(nomes)); w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, met in enumerate(metr):
        ax.bar(x + k * w, [resultados[n][met][0] for n in nomes], w, label=met)
    ax.set_xticks(x + w / 2); ax.set_xticklabels(nomes)
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Comparacao dos modelos")
    fig.tight_layout(); fig.savefig(caminho, dpi=130); plt.close(fig)
