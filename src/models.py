"""Modèles utilisés pour HYPERAKTIV.

Chaque fabrique renvoie un Pipeline scikit-learn complet :
    [sélection de caractéristiques] -> [normalisation] -> [modèle]
Le Pipeline est ré-entraîné de zéro dans chaque fold : rien n'est appris sur le test.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import TsfreshSelector

TABPFN_MAX_FEATURES = 500


def logreg_article():
    """Régression logistique avec EXACTEMENT les hyperparamètres de l'article."""
    return LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                              random_state=0, solver="liblinear")


def tabpfn():
    """TabPFN v2 (Hollmann et al., Nature 2025) : un transformer pré-entraîné sur des
    millions de jeux de données tabulaires synthétiques. Il ne s'entraîne pas au sens
    classique : il "lit" le jeu d'entraînement en contexte et prédit directement.
    Très adapté aux petits échantillons (< 1000 lignes). On utilise la v2, dont les
    poids sont téléchargeables sans compte (les versions >= 2.5 exigent une licence).
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, random_state=42, device="cpu")


MODELS = {"LR_article": logreg_article, "TabPFN": tabpfn}


def make_pipeline(model_name, select_in_fold=True):
    """select_in_fold=False : sélection/normalisation déjà faites en amont sur tout le
    dataset (protocole de l'article, avec fuite) -> le pipeline ne contient que le modèle.
    """
    steps = []
    if select_in_fold:
        cap = TABPFN_MAX_FEATURES if model_name == "TabPFN" else None
        steps += [("select", TsfreshSelector(max_features=cap)), ("scale", StandardScaler())]
    steps.append(("model", MODELS[model_name]()))
    return Pipeline(steps)
