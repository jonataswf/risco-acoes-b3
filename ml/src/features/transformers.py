"""Transformadores customizados usados dentro dos Pipelines do scikit-learn."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    """Limita (winsoriza) cada indicador aos percentis aprendidos no treino.

    Os limites sao calculados somente com os dados de treino (fit) e depois
    aplicados aos dados de teste (transform). Dentro da validacao cruzada isso
    evita que informacao das particoes de teste vaze para o treinamento.
    """

    def __init__(self, limites=(0.01, 0.99)):
        self.limites = limites

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        inferior, superior = self.limites
        self.inferior_ = np.nanquantile(X, inferior, axis=0)   # percentil 1%
        self.superior_ = np.nanquantile(X, superior, axis=0)   # percentil 99%
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.inferior_, self.superior_)
