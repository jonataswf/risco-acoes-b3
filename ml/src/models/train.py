"""Modelos: constroi RF/SVM/KNN e avalia com validacao cruzada k-fold.

Com com_preprocessamento=True cada modelo vira um Pipeline que comeca pela
imputacao (mediana) e pela winsorizacao. Assim, na validacao cruzada, esses
parametros sao aprendidos apenas com o treino de cada particao (sem vazamento).
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

from ..features.transformers import Winsorizer

SCORING = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]


def _escala(nome: str, rs: int):
    """Padronizacao (z-score) ou transformacao por quantis (robusta a outliers)."""
    if nome == "quantis":
        return QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                   random_state=rs)
    return StandardScaler()


def construir_modelos(cfg: dict, com_preprocessamento: bool = False) -> dict:
    t = cfg["treino"]
    m = t["modelos"]
    rs = t["random_state"]
    cw = "balanced" if t.get("balancear_classes") else None   # compensa a classe Alto

    pre = []
    if com_preprocessamento:
        limites = tuple(cfg["features"]["winsor_limites"])   # percentis 1% e 99%
        pre = [("imputador", SimpleImputer(strategy="median")),
               ("winsorizador", Winsorizer(limites))]

    rf_cfg, svm_cfg, knn_cfg = m["random_forest"], m["svm"], m["knn"]
    rf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"], max_depth=rf_cfg.get("max_depth"),
        min_samples_leaf=rf_cfg.get("min_samples_leaf", 1),
        max_features=rf_cfg.get("max_features", "sqrt"),
        class_weight=cw, random_state=rs, n_jobs=-1)

    return {
        "Random Forest": Pipeline(pre + [("clf", rf)]) if pre else rf,
        # SVM e KNN dependem de distancias -> exigem escala comum entre indicadores
        "SVM": Pipeline(pre + [
            ("escala", _escala(svm_cfg.get("escala", "padrao"), rs)),
            ("clf", SVC(C=svm_cfg["C"], kernel=svm_cfg["kernel"],
                        gamma=svm_cfg.get("gamma", "scale"), probability=True,
                        class_weight=cw, random_state=rs))]),
        "KNN": Pipeline(pre + [
            ("escala", _escala(knn_cfg.get("escala", "padrao"), rs)),
            ("clf", KNeighborsClassifier(
                n_neighbors=knn_cfg["n_neighbors"],
                weights=knn_cfg.get("weights", "uniform")))]),
    }


def avaliar_cv(modelos: dict, X, y, cfg: dict) -> dict:
    t = cfg["treino"]
    skf = StratifiedKFold(n_splits=t["k_fold"], shuffle=True,
                          random_state=t["random_state"])
    resultados = {}
    for nome, mod in modelos.items():
        cvr = cross_validate(mod, X, y, cv=skf, scoring=SCORING)
        resultados[nome] = {s: [float(cvr["test_" + s].mean()),
                                float(cvr["test_" + s].std())] for s in SCORING}
    return resultados
