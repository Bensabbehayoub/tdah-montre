"""Sélection de caractéristiques, apprise UNIQUEMENT sur les données d'entraînement.

TsfreshSelector est un transformateur scikit-learn : placé dans un Pipeline, il est
ré-ajusté (fit) sur le train de chaque fold, puis simplement appliqué (transform)
aux données de validation / test. C'est ce qui garantit l'absence de fuite.
"""
from pathlib import Path

import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator, TransformerMixin
from tsfresh.feature_selection.relevance import calculate_relevance_table

# Cache disque des tests tsfresh : sur un même ensemble de patients d'entraînement,
# le résultat est identique quel que soit le modèle qui suit. On ne le calcule donc
# qu'une fois (gain de temps x5 quand on compare plusieurs modèles sur les mêmes
# folds). Le cache ne change aucun résultat, il évite seulement de recalculer.
_memory = Memory(Path(__file__).resolve().parents[1] / "data/cache", verbose=0)


@_memory.cache
def _relevance_table(X, y, fdr_level):
    return calculate_relevance_table(X, y, fdr_level=fdr_level)


class TsfreshSelector(BaseEstimator, TransformerMixin):
    """Même sélection que l'article (tsfresh `select_features`), avec deux garde-fous.

    1. tsfresh teste chaque caractéristique (test univarié, p-value) puis applique la
       correction de Benjamini-Hochberg (FDR) : sont retenues les caractéristiques
       "significatives". C'est exactement ce que fait `select_features`.
    2. Si AUCUNE n'est retenue (aucun signal significatif), on garde toutes les
       caractéristiques non constantes, plutôt que de planter.
    3. Si on en garde plus que `max_features` (TabPFN accepte ~500 colonnes max),
       on garde les `max_features` de plus petite p-value (équivalent à SelectKBest).
    """

    def __init__(self, max_features=None, fdr_level=0.05):
        self.max_features = max_features
        self.fdr_level = fdr_level

    def fit(self, X, y):
        X = pd.DataFrame(X)
        non_constant = X.columns[X.nunique() > 1]
        table = _relevance_table(X[non_constant], pd.Series(y, index=X.index), self.fdr_level)
        table = table.dropna(subset=["p_value"]).sort_values("p_value")
        selected = table[table["relevant"]]
        self.n_fdr_selected_ = len(selected)          # combien passent le test FDR
        if selected.empty:
            selected = table                          # garde-fou n°2
        if self.max_features is not None:
            selected = selected.head(self.max_features)  # garde-fou n°3
        self.columns_ = selected.index.tolist()
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.columns_]
