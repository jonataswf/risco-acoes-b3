"""Figuras da versao final do TCC no formato do Manual do MBA USP/Esalq.

Sem titulo, sem linhas de grade, sem borda e sem preenchimento; eixos em linha
preta continua de 1,5 pt; textos em preto, fonte Arial (Liberation Sans) ate 11 pt.
Uso: python -m src.figuras_tcc   (le os JSON de ml/artifacts/experimentos/)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from .config import ML_DIR

EXP = ML_DIR / "artifacts" / "experimentos"
FIG = EXP / "figuras"
CORES = {"Random Forest": "#2a78d6", "SVM": "#eb6834", "KNN": "#1baf7a"}
MARCAS = {"Random Forest": "o", "SVM": "s", "KNN": "^"}
NOMES = {"liq_corrente": "Liquidez Corrente", "div_liq_ebit": "Dív. Líquida/EBIT",
         "roe": "ROE", "roic": "ROIC", "margem_liquida": "Margem Líquida",
         "margem_ebit": "Margem EBIT", "roa": "ROA", "pl": "P/L", "pvp": "P/VP",
         "dy": "Dividend Yield", "liq_media_diaria": "Liquidez Média Diária"}
CM = 1 / 2.54

plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.linewidth": 1.5, "axes.edgecolor": "black", "axes.labelcolor": "black",
    "axes.grid": False, "xtick.color": "black", "ytick.color": "black",
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.facecolor": "white", "figure.facecolor": "white"})

dec2 = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
dec1 = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
inteiro = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))


def ler(nome):
    return json.loads((EXP / f"{nome}.json").read_text(encoding="utf-8"))


def eixos(ax):
    """Apenas os eixos principais (esquerdo e inferior), pretos e com 1,5 pt."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(1.5)
        ax.spines[s].set_color("black")
    ax.tick_params(width=1.0, length=4, labelsize=10)


def painel(ax, letra):
    ax.text(-0.16, 1.06, letra, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left")


def fig_pontuacao():
    """Acoes e erros do Random Forest por pontuacao de risco (0 a 18)."""
    d = ler("fronteira")
    s = [p["pontuacao"] for p in d["por_pontuacao"]]
    n = [p["acoes"] for p in d["por_pontuacao"]]
    e = [p["erros"] for p in d["por_pontuacao"]]
    fig, ax = plt.subplots(figsize=(16 * CM, 7 * CM))
    ax.bar(s, n, width=0.8, color="#2a78d6", label="Ações")
    ax.bar(s, e, width=0.45, color="#eb6834", label="Erros do Random Forest")
    for corte in (5.5, 12.5):
        ax.axvline(corte, color="black", linewidth=1.0, linestyle=(0, (4, 3)))
    topo = max(n) * 1.12
    for x, txt in ((2.5, "Risco baixo"), (9.0, "Risco médio"), (15.5, "Risco alto")):
        ax.text(x, topo, txt, ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, topo * 1.12)
    ax.set_xticks(range(0, 19))
    ax.set_xlabel("Pontuação de risco")
    ax.set_ylabel("Número de ações")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
    eixos(ax)
    fig.savefig(FIG / "fig_pontuacao_erros.png")
    plt.close(fig)


def fig_importancia():
    """Importancia dos indicadores: impureza (A) e permutacao (B), mesma ordem."""
    d = ler("permutacao")
    at = d["atributos"]
    ordem = np.argsort(d["permutacao_media"])          # menor -> maior (barh de baixo p/ cima)
    rot = [NOMES[at[i]] for i in ordem]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 8 * CM), sharey=True)
    a.barh(rot, [d["impureza_media"][i] for i in ordem], color="#2a78d6", height=0.6)
    b.barh(rot, [d["permutacao_media"][i] for i in ordem],
           xerr=[d["permutacao_dp"][i] for i in ordem], color="#2a78d6", height=0.6,
           error_kw={"elinewidth": 1.0, "ecolor": "black", "capsize": 2})
    a.set_xlabel("Redução média de impureza")
    b.set_xlabel("Queda no F1-macro")
    for ax, letra in ((a, "A"), (b, "B")):
        eixos(ax)
        ax.xaxis.set_major_formatter(dec2)
        painel(ax, letra)
    b.tick_params(axis="y", length=0)
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(FIG / "fig_importancia.png")
    plt.close(fig)


def fig_validacao():
    """Curvas de validacao: n. de arvores (RF), k (KNN) e C (SVM)."""
    v = ler("validacao")
    fig, axs = plt.subplots(1, 3, figsize=(16 * CM, 6.2 * CM))
    cfg = [("Random Forest", "Número de árvores", True, "A"),
           ("KNN", "Número de vizinhos (k)", False, "B"),
           ("SVM", "Parâmetro C", True, "C")]
    for ax, (n, xl, log, letra) in zip(axs, cfg):
        d = v[n]
        x = d["valores"]
        ax.plot(x, d["treino_media"], color=CORES[n], linestyle=(0, (4, 2)), linewidth=1.5,
                marker=MARCAS[n], markersize=4, markerfacecolor="white", label="Treino")
        ax.plot(x, d["teste_media"], color=CORES[n], linewidth=2, marker=MARCAS[n],
                markersize=5, label="Validação")
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}".replace(".", ",")))
        ax.set_xlabel(xl)
        ax.yaxis.set_major_formatter(dec2)
        eixos(ax)
        painel(ax, letra)
    axs[0].set_ylabel("F1-macro")
    axs[0].set_ylim(0.9, 1.005)
    axs[1].set_ylim(0.75, 1.01)
    axs[2].set_ylim(0.0, 1.05)
    axs[2].legend(loc="lower right", fontsize=9)
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(FIG / "fig_validacao.png")
    plt.close(fig)


def fig_aprendizado():
    """Curva de aprendizado: F1-macro de validacao x numero de acoes no treino."""
    a = ler("aprendizado")
    fig, ax = plt.subplots(figsize=(16 * CM, 7.5 * CM))
    for n in ["Random Forest", "SVM", "KNN"]:
        d = a[n]
        ax.plot(d["n_treino"], d["teste_media"], color=CORES[n], linewidth=2,
                marker=MARCAS[n], markersize=5, label=n)
        ax.text(d["n_treino"][-1] + 8, d["teste_media"][-1], n, color="black",
                va="center", fontsize=10)
    ax.set_xlabel("Número de ações no treinamento")
    ax.set_ylabel("F1-macro (validação)")
    ax.set_xlim(30, 560)
    ax.yaxis.set_major_formatter(dec2)
    ax.legend(loc="lower right", bbox_to_anchor=(0.88, 0.02), fontsize=10)
    eixos(ax)
    fig.savefig(FIG / "fig_aprendizado.png")
    plt.close(fig)


def fig_arquitetura():
    """Arquitetura em tres camadas (coordenadas em cm; 16 x 7,4 cm)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig = plt.figure(figsize=(16 * CM, 7.4 * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    fs = 8.5

    def caixa(x, y, w, h, txt, grossa=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    linewidth=1.8 if grossa else 1.0, edgecolor="black",
                                    facecolor="white"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    def moldura(x, y, w, h):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2",
                                    linewidth=0.9, edgecolor="black", facecolor="none",
                                    linestyle=(0, (4, 3))))

    def seta(p1, p2, dupla=False):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>" if dupla else "-|>",
                                     mutation_scale=8, linewidth=1.0, color="black",
                                     shrinkA=0, shrinkB=0))

    # camada 1 (linha superior)
    y1, h1, w1, gap = 4.25, 2.0, 2.75, 0.45
    caixa(0.1, y1, 2.55, h1, "Extrato do\nStatus Invest\n(616 ações)")
    xs = [3.25 + i * (w1 + gap) for i in range(4)]
    textos = ["Rotulação\n(pontuação\nde 0 a 18)", "Pré-\nprocessamento\n(mediana e\nwinsorização)",
              "Treino e\navaliação\n(RF, SVM\ne KNN)", "Modelo final\n(model.joblib)"]
    for i, (x, t) in enumerate(zip(xs, textos)):
        caixa(x, y1, w1, h1, t, grossa=(i == 3))
    seta((2.65, y1 + h1 / 2), (xs[0], y1 + h1 / 2))
    for a, b in zip(xs[:-1], xs[1:]):
        seta((a + w1, y1 + h1 / 2), (b, y1 + h1 / 2))
    moldura(3.05, 3.95, 12.85, 2.6)
    ax.text(3.1, 6.78, "Camada 1: dados e modelos (Python, pandas e scikit-learn)",
            fontsize=fs, ha="left", va="center")

    # ligacao: a API carrega o modelo final
    xm = xs[3] + w1 / 2
    ax.plot([xm, xm], [y1, 3.45], color="black", linewidth=1.0)
    ax.plot([xm, 5.45], [3.45, 3.45], color="black", linewidth=1.0)
    seta((5.45, 3.45), (5.45, 2.4))
    ax.text(9.6, 3.53, "a API carrega o modelo final", ha="center", va="bottom", fontsize=fs)

    # camadas 2 e 3 (linha inferior) em conteineres Docker
    y2, h2 = 0.5, 1.9
    caixa(3.25, y2, 4.4, h2, "Camada 2: API REST\n(FastAPI)\n/health, /modelo,\n/acoes, /classificar")
    caixa(8.75, y2, 3.3, h2, "Camada 3:\npainel web\n(React)")
    seta((7.65, y2 + h2 / 2), (8.75, y2 + h2 / 2), dupla=True)
    ax.text(8.2, y2 + h2 / 2 + 0.12, "JSON", ha="center", va="bottom", fontsize=7.5)
    moldura(3.05, 0.2, 9.25, 2.75)
    ax.text(12.2, 2.72, "Contêineres Docker", fontsize=fs, ha="right", va="center")
    seta((12.05, y2 + h2 / 2), (13.25, y2 + h2 / 2), dupla=True)
    ax.text(14.55, y2 + h2 / 2, "Investidor\npessoa física", ha="center", va="center", fontsize=fs)
    fig.savefig(FIG / "fig_arquitetura.png", bbox_inches=None, facecolor="white", transparent=False)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_arquitetura()
    fig_pontuacao()
    fig_importancia()
    fig_validacao()
    fig_aprendizado()
    print("figuras salvas em", FIG)


if __name__ == "__main__":
    main()
