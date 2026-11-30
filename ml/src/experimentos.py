"""Experimentos complementares da versao final do TCC.

Cada etapa grava um JSON em ml/artifacts/experimentos/ e pode ser executada
separadamente (as mais pesadas levam cerca de 1 a 2 minutos em 2 nucleos):

    python -m src.experimentos descritiva
    python -m src.experimentos aninhada_rf_0 ... aninhada_rf_4   (idem svm, knn, ref)
    python -m src.experimentos consolidar robustez sensibilidade
    python -m src.experimentos permutacao aprendizado validacao fronteira exemplos

Validacao principal: CV aninhada repetida (5 repeticoes x 10 particoes externas,
com 5 particoes internas para a busca em grade dos hiperparametros).

Protocolo comum: a imputacao pela mediana e a winsorizacao (percentis 1% e 99%)
ficam dentro do Pipeline e sao ajustadas somente com o treino de cada particao.
"""
import copy
import json
import sys
import time
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_validate,
                                     learning_curve, validation_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import ML_DIR, load_config
from .data.loader import carregar_csv
from .features.preprocess import montar_features
from .features.transformers import Winsorizer
from .labeling.labeler import rotular

CLASSES = ["Baixo", "Medio", "Alto"]
METRICAS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
SAIDA = ML_DIR / "artifacts" / "experimentos"
RS = 42
PRINCIPAIS = ["Random Forest", "SVM", "KNN"]
REFERENCIAS = ["Classe majoritaria", "Regressao Logistica", "Arvore de Decisao"]


# --------------------------------------------------------------------- dados
def carregar(cfg, sem_rotulo=False):
    """CSV -> rotulo -> matriz de atributos BRUTA (o tratamento fica no Pipeline)."""
    df = carregar_csv(cfg)
    base = rotular(df, cfg)
    c = copy.deepcopy(cfg)
    c["features"]["excluir_indicadores_do_rotulo"] = sem_rotulo
    X, y, nomes = montar_features(base, c, preprocessar=False)
    return df, base, X, y, nomes


def pre(cfg):
    """Etapas iniciais de todo Pipeline: imputacao pela mediana e winsorizacao."""
    return [("imputador", SimpleImputer(strategy="median")),
            ("winsorizador", Winsorizer(tuple(cfg["features"]["winsor_limites"])))]


def quantis():
    return QuantileTransformer(n_quantiles=200, output_distribution="normal",
                               random_state=RS)


# ------------------------------------------------ modelos e grades de busca
def espacos(cfg):
    """Pipeline e grade de hiperparametros de cada algoritmo."""
    p = pre(cfg)
    return {
        "Random Forest": (
            Pipeline(p + [("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=RS, n_jobs=1))]),
            {"clf__max_depth": [None, 8], "clf__min_samples_leaf": [1, 3],
             "clf__max_features": ["sqrt", None]}),
        "SVM": (
            Pipeline(p + [("escala", StandardScaler()),
                          ("clf", SVC(kernel="rbf", class_weight="balanced",
                                      random_state=RS))]),
            {"escala": [StandardScaler(), quantis()], "clf__C": [0.1, 1, 10, 100, 1000],
             "clf__gamma": ["scale", 0.001, 0.01, 0.1, 1]}),
        "KNN": (
            Pipeline(p + [("escala", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"escala": [StandardScaler(), quantis()],
             "clf__n_neighbors": [3, 5, 7, 11, 15, 21],
             "clf__weights": ["uniform", "distance"]}),
        # modelos de referencia (linhas de base)
        "Classe majoritaria": (
            Pipeline(p + [("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "Regressao Logistica": (
            Pipeline(p + [("escala", StandardScaler()),
                          ("clf", LogisticRegression(class_weight="balanced",
                                                     max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        "Arvore de Decisao": (
            Pipeline(p + [("clf", DecisionTreeClassifier(class_weight="balanced",
                                                         random_state=RS))]),
            {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5]}),
    }


def _slug(nome):
    s = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode()
    return s.lower().replace(" ", "_")


def _txt(params):
    """Converte objetos (ex.: StandardScaler) em texto para gravar no JSON."""
    return {k: (type(v).__name__ if hasattr(v, "fit") else v) for k, v in params.items()}


def modelo_final(nome, cfg):
    """Pipeline com os hiperparametros escolhidos na busca em grade da base completa."""
    pipe, _ = espacos(cfg)[nome]
    arq = SAIDA / f"aninhada_{_slug(nome)}_r0.json"
    params = json.loads(arq.read_text(encoding="utf-8"))["hiperparametros_finais"]
    ajuste = {}
    for k, v in params.items():
        if k == "escala":
            v = quantis() if v == "QuantileTransformer" else StandardScaler()
        ajuste[k] = v
    return clone(pipe).set_params(**ajuste)


def _metricas(y, p):
    return {"accuracy": accuracy_score(y, p),
            "precision_macro": precision_score(y, p, average="macro", zero_division=0),
            "recall_macro": recall_score(y, p, average="macro", zero_division=0),
            "f1_macro": f1_score(y, p, average="macro", zero_division=0)}


def _resumo(valores_por_metrica):
    return {m: [float(np.mean(v)), float(np.std(v))] for m, v in valores_por_metrica.items()}


# ------------------------------------------------------------------- etapas
def descritiva(cfg):
    """Estatisticas descritivas e ausencias dos 11 indicadores (base bruta e rotulada)."""
    df, base, X, y, nomes = carregar(cfg)
    col = cfg["colunas"]
    bruto = df[[col[n] for n in nomes]].astype(float)
    bruto.columns = nomes
    linhas = []
    for n in nomes:
        s = X[n]
        linhas.append({"indicador": n, "ausentes_csv": int(bruto[n].isna().sum()),
                       "ausentes_base": int(s.isna().sum()),
                       "p25": float(s.quantile(.25)), "mediana": float(s.median()),
                       "p75": float(s.quantile(.75)), "min": float(s.min()),
                       "max": float(s.max())})
    rot = [col[k] for k in cfg["rotulacao"]["indicadores"]]
    falta = df[rot].isna()
    return {"n_csv": int(len(df)), "n_base": int(len(base)),
            "excluidas": int(len(df) - len(base)),
            "ausencia_por_indicador_do_rotulo": {c: int(falta[c].sum()) for c in rot},
            "distribuicao": base["classe_risco"].value_counts().to_dict(),
            "pontuacao": base["score_risco"].value_counts().sort_index().to_dict(),
            "indicadores": linhas}


def _aninhada(nome, cfg, rep=0):
    """Validacao cruzada aninhada: 10 particoes externas e 5 internas (busca em grade).

    Cada repeticao usa outra semente para sortear as particoes; todos os modelos
    da mesma repeticao enxergam exatamente as mesmas particoes (comparacao pareada).
    """
    _, base, X, y, _ = carregar(cfg)
    pipe, grade = espacos(cfg)[nome]
    semente = RS + rep
    externo = StratifiedKFold(10, shuffle=True, random_state=semente)
    interno = StratifiedKFold(5, shuffle=True, random_state=semente)
    por_metrica = {m: [] for m in METRICAS}
    particoes, escolhidos = [], []
    oof = np.empty(len(y), dtype=object)
    for i, (tr, te) in enumerate(externo.split(X, y), start=1):
        if grade:   # a busca em grade enxerga somente o treino da particao externa
            busca = GridSearchCV(clone(pipe), grade, scoring="f1_macro",
                                 cv=interno, n_jobs=2)
            busca.fit(X.iloc[tr], y[tr])
            modelo, escolha = busca.best_estimator_, _txt(busca.best_params_)
        else:
            modelo, escolha = clone(pipe).fit(X.iloc[tr], y[tr]), {}
        pred = modelo.predict(X.iloc[te])
        oof[te] = pred
        m = _metricas(y[te], pred)
        for k, v in m.items():
            por_metrica[k].append(v)
        particoes.append({"particao": i, **m})
        escolhidos.append(escolha)
    final = {}
    if grade and rep == 0:   # hiperparametros do modelo final: busca na base completa
        busca = GridSearchCV(clone(pipe), grade, scoring="f1_macro",
                             cv=StratifiedKFold(10, shuffle=True, random_state=RS), n_jobs=2)
        busca.fit(X, y)
        final = _txt(busca.best_params_)
    oof = oof.astype(str)
    return {"modelo": nome, "repeticao": rep, "resumo": _resumo(por_metrica),
            "particoes": particoes,
            "hiperparametros_por_particao": escolhidos, "hiperparametros_finais": final,
            "matriz_confusao": confusion_matrix(y, oof, labels=CLASSES).tolist(),
            "relatorio": classification_report(y, oof, labels=CLASSES, output_dict=True,
                                               zero_division=0),
            "oof": oof.tolist(), "tickers": base[cfg["colunas"]["ticker"]].tolist()}


def _salvar_aninhada(nomes, cfg, rep=0):
    for nome in nomes:
        t = time.time()
        res = _aninhada(nome, cfg, rep)
        (SAIDA / f"aninhada_{_slug(nome)}_r{rep}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2, default=_conv), encoding="utf-8")
        r = res["resumo"]
        print(f"  r{rep} {nome:20s} acc={r['accuracy'][0]:.3f}+-{r['accuracy'][1]:.3f} "
              f"f1={r['f1_macro'][0]:.3f}+-{r['f1_macro'][1]:.3f} "
              f"final={res['hiperparametros_finais']} ({time.time() - t:.0f}s)")


def t_corrigido(a, b, frac_teste=0.1):
    """Teste t pareado com a correcao de Nadeau e Bengio (2003) para CV repetida."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("inf"), 0.0
    t = d.mean() / np.sqrt((1 / k + frac_teste / (1 - frac_teste)) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def consolidar(cfg, n_rep=5):
    """Junta as repeticoes da CV aninhada: medias, testes pareados e hiperparametros."""
    from collections import Counter
    modelos = PRINCIPAIS + REFERENCIAS
    escores, escolhas, cms, relatorios = {}, {}, {}, {}
    for n in modelos:
        escores[n] = {m: [] for m in METRICAS}
        escolhas[n] = Counter()
        for r in range(n_rep):
            d = json.loads((SAIDA / f"aninhada_{_slug(n)}_r{r}.json").read_text(encoding="utf-8"))
            for p in d["particoes"]:
                for m in METRICAS:
                    escores[n][m].append(p[m])
            for e in d["hiperparametros_por_particao"]:
                escolhas[n][json.dumps(e, sort_keys=True)] += 1
            if r == 0:
                cms[n] = d["matriz_confusao"]
                relatorios[n] = d["relatorio"]
    pares = [("Random Forest", b) for b in modelos if b != "Random Forest"] + [("SVM", "KNN")]
    testes = []
    for a, b in pares:
        t, p = t_corrigido(escores[a]["f1_macro"], escores[b]["f1_macro"])
        testes.append({"a": a, "b": b, "dif_f1": float(np.mean(escores[a]["f1_macro"])
                                                    - np.mean(escores[b]["f1_macro"])),
                       "t": t, "p": p})
    finais = {n: json.loads((SAIDA / f"aninhada_{_slug(n)}_r0.json").read_text(
        encoding="utf-8"))["hiperparametros_finais"] for n in modelos}
    return {"esquema": f"CV aninhada: {n_rep} repeticoes x 10 particoes externas (5 internas)",
            "n_particoes": len(escores["Random Forest"]["f1_macro"]),
            "resumo": {n: _resumo(e) for n, e in escores.items()},
            "testes_f1_macro": testes,
            "hiperparametros_escolhidos": {n: escolhas[n].most_common() for n in modelos},
            "hiperparametros_finais": finais,
            "matriz_confusao_r0": cms, "relatorio_r0": relatorios, "escores": escores}


def robustez(cfg):
    """Desempenho sem os 5 indicadores que definem o rotulo (10 x 3)."""
    _, _, Xr, yr, nomes_r = carregar(cfg, sem_rotulo=True)
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RS)
    res = {}
    for n in PRINCIPAIS + ["Classe majoritaria"]:
        r = cross_validate(modelo_final(n, cfg), Xr, yr, cv=cv, scoring=METRICAS, n_jobs=2)
        res[n] = _resumo({m: r["test_" + m] for m in METRICAS})
    return {"atributos": nomes_r, "esquema": "10 particoes x 3 repeticoes", "resultados": res}


CENARIOS = {
    "Base": {},
    "Cortes 1 ponto abaixo": {"cortes": (4, 11)},
    "Cortes 1 ponto acima": {"cortes": (6, 13)},
    "Faixas 20% mais rigidas": {"fator": 1.2},
    "Faixas 20% mais brandas": {"fator": 0.8},
    "Pesos iguais": {"pesos_iguais": True, "cortes": (3, 7)},
}


def cfg_cenario(cfg, spec):
    """Altera faixas, pesos ou cortes da regra de rotulacao."""
    c = copy.deepcopy(cfg)
    rot = c["rotulacao"]
    if "fator" in spec:
        for ind in rot["indicadores"].values():
            # mais rigido: exige mais de quem e "maior melhor" e menos de quem e "menor melhor"
            f = spec["fator"] if ind["direcao"] == "maior_melhor" else 1 / spec["fator"]
            ind["faixas"] = {k: v * f for k, v in ind["faixas"].items()}
    if spec.get("pesos_iguais"):
        for ind in rot["indicadores"].values():
            ind["peso"] = 1
    if "cortes" in spec:
        rot["cortes"] = {"baixo_ate": spec["cortes"][0], "medio_ate": spec["cortes"][1]}
    return c


def sensibilidade(cfg):
    """Quanto o rotulo e o desempenho mudam quando a regra de rotulacao muda."""
    df, base, X, _, _ = carregar(cfg)
    y_base = base["classe_risco"].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RS)
    saida = []
    for nome, spec in CENARIOS.items():
        c = cfg_cenario(cfg, spec)
        y = rotular(df, c)["classe_risco"].to_numpy()   # mesmas 522 acoes, novo rotulo
        linha = {"cenario": nome,
                 "distribuicao": {k: int((y == k).sum()) for k in CLASSES},
                 "kappa_vs_base": float(cohen_kappa_score(y_base, y)),
                 "mudaram_de_classe": int((y != y_base).sum())}
        for n in PRINCIPAIS:
            r = cross_validate(modelo_final(n, cfg), X, y, cv=cv,
                               scoring=["accuracy", "f1_macro"], n_jobs=2)
            linha[n] = {"accuracy": float(r["test_accuracy"].mean()),
                        "f1_macro": float(r["test_f1_macro"].mean())}
        saida.append(linha)
    return {"esquema": "10 particoes x 3 repeticoes", "cenarios": saida}


def permutacao(cfg):
    """Importancia por permutacao (no teste de cada particao) e por impureza."""
    _, _, X, y, nomes = carregar(cfg)
    skf = StratifiedKFold(10, shuffle=True, random_state=RS)
    perm, impureza = [], []
    for tr, te in skf.split(X, y):
        m = modelo_final("Random Forest", cfg).fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="f1_macro",
                                   n_repeats=20, random_state=RS, n_jobs=2)
        perm.append(r.importances_mean)
        impureza.append(m.named_steps["clf"].feature_importances_)
    perm, impureza = np.array(perm), np.array(impureza)
    return {"atributos": nomes,
            "permutacao_media": perm.mean(0).tolist(), "permutacao_dp": perm.std(0).tolist(),
            "impureza_media": impureza.mean(0).tolist(), "impureza_dp": impureza.std(0).tolist()}


def aprendizado(cfg):
    """Curva de aprendizado: F1-macro conforme cresce o numero de acoes no treino."""
    _, _, X, y, _ = carregar(cfg)
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RS)
    out = {}
    for n in PRINCIPAIS:
        ns, tr, te = learning_curve(modelo_final(n, cfg), X, y,
                                    train_sizes=np.linspace(0.1, 1.0, 10), cv=cv,
                                    scoring="f1_macro", n_jobs=2, shuffle=True,
                                    random_state=RS)
        out[n] = {"n_treino": ns.tolist(), "treino_media": tr.mean(1).tolist(),
                  "treino_dp": tr.std(1).tolist(), "teste_media": te.mean(1).tolist(),
                  "teste_dp": te.std(1).tolist()}
    return out


def validacao(cfg):
    """Curvas de validacao (um hiperparametro por vez) e ablacao do balanceamento."""
    _, _, X, y, _ = carregar(cfg)
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=RS)
    curvas = {"Random Forest": ("clf__n_estimators", [5, 10, 25, 50, 100, 200, 300, 500]),
              "KNN": ("clf__n_neighbors", [1, 3, 5, 7, 9, 11, 15, 21, 31, 41]),
              "SVM": ("clf__C", [0.01, 0.1, 1, 10, 100, 1000])}
    out = {}
    for n, (param, valores) in curvas.items():
        tr, te = validation_curve(modelo_final(n, cfg), X, y, param_name=param,
                                  param_range=valores, cv=cv, scoring="f1_macro", n_jobs=2)
        out[n] = {"parametro": param, "valores": valores,
                  "treino_media": tr.mean(1).tolist(), "teste_media": te.mean(1).tolist(),
                  "teste_dp": te.std(1).tolist()}
    # ablacao: o que acontece com a classe Alto sem o balanceamento de classes
    skf = StratifiedKFold(10, shuffle=True, random_state=RS)
    ablacao = {}
    for n in ["Random Forest", "SVM"]:
        for cw in ["balanced", None]:
            m = modelo_final(n, cfg).set_params(clf__class_weight=cw)
            p = cross_val_predict(m, X, y, cv=skf, n_jobs=2)
            rep = classification_report(y, p, labels=CLASSES, output_dict=True,
                                        zero_division=0)
            ablacao[f"{n} | {cw or 'sem balanceamento'}"] = {
                "accuracy": float(accuracy_score(y, p)),
                "f1_macro": float(f1_score(y, p, average="macro")),
                "recall_alto": float(rep["Alto"]["recall"]),
                "precisao_alto": float(rep["Alto"]["precision"])}
    out["ablacao_balanceamento"] = ablacao
    return out


def fronteira(cfg):
    """Onde o Random Forest erra: distancia da pontuacao ate o corte de classe."""
    _, base, _, y, _ = carregar(cfg)
    d = json.loads((SAIDA / "aninhada_random_forest_r0.json").read_text(encoding="utf-8"))
    pred = np.array(d["oof"])
    score = base["score_risco"].to_numpy()
    c = cfg["rotulacao"]["cortes"]
    dist = np.minimum(np.abs(score - (c["baixo_ate"] + 0.5)),
                      np.abs(score - (c["medio_ate"] + 0.5))) - 0.5
    erro = pred != y
    por_pontuacao = []
    for s in sorted(set(score)):
        msk = score == s
        por_pontuacao.append({"pontuacao": int(s), "acoes": int(msk.sum()),
                              "erros": int((erro & msk).sum())})
    col = cfg["colunas"]["ticker"]
    erros = base.loc[erro, [col, "score_risco", "classe_risco"]].assign(
        previsto=pred[erro]).to_dict("records")
    return {"erros_total": int(erro.sum()), "acoes_total": int(len(y)),
            "acoes_ate_1_ponto": int((dist <= 1).sum()),
            "erros_ate_1_ponto": int((erro & (dist <= 1)).sum()),
            "acoes_ate_2_pontos": int((dist <= 2).sum()),
            "erros_ate_2_pontos": int((erro & (dist <= 2)).sum()),
            "por_pontuacao": por_pontuacao, "erros": erros}


def exemplos(cfg):
    """Probabilidades fora da particao (OOF) do Random Forest para todas as acoes."""
    _, base, X, y, nomes = carregar(cfg)
    skf = StratifiedKFold(10, shuffle=True, random_state=RS)
    m = modelo_final("Random Forest", cfg)
    proba = cross_val_predict(m, X, y, cv=skf, method="predict_proba", n_jobs=2)
    classes = sorted(set(y))                       # ordem interna do scikit-learn
    tab = base[[cfg["colunas"]["ticker"], "score_risco", "classe_risco"]].copy()
    for i, c in enumerate(classes):
        tab[f"p_{c}"] = proba[:, i]
    tab["classe_modelo"] = [classes[i] for i in proba.argmax(1)]
    tab["confianca"] = proba.max(1)
    for n in nomes:
        tab[n] = X[n].to_numpy()
    tab.to_csv(SAIDA / "probabilidades_oof.csv", index=False, encoding="utf-8")
    return {"confianca_media": float(tab["confianca"].mean()),
            "confianca_media_acertos": float(tab.loc[tab.classe_modelo == tab.classe_risco,
                                                     "confianca"].mean()),
            "confianca_media_erros": float(tab.loc[tab.classe_modelo != tab.classe_risco,
                                                   "confianca"].mean()),
            "n": int(len(tab))}


def _conv(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


GRUPOS = {"rf": ["Random Forest"], "svm": ["SVM"], "knn": ["KNN"], "ref": REFERENCIAS}

ETAPAS = {
    "descritiva": descritiva, "consolidar": consolidar,
    "robustez": robustez, "sensibilidade": sensibilidade,
    "permutacao": permutacao, "aprendizado": aprendizado, "validacao": validacao,
    "fronteira": fronteira, "exemplos": exemplos,
}


def main(argv):
    cfg = load_config()
    SAIDA.mkdir(parents=True, exist_ok=True)
    for etapa in argv or list(ETAPAS):
        t = time.time()
        if etapa.startswith("aninhada_"):          # ex.: aninhada_rf_3 -> grupo rf, repeticao 3
            _, grupo, r = etapa.split("_")
            res = _salvar_aninhada(GRUPOS[grupo], cfg, int(r))
        else:
            res = ETAPAS[etapa](cfg)
        if res is not None:
            (SAIDA / f"{etapa}.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2, default=_conv),
                encoding="utf-8")
        print(f"[{etapa}] concluida em {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
