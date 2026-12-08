"""Chargement des données HYPERAKTIV.

Deux configurations :
  - "public85"  : dataset public OSF. 85 patients ayant de l'actigraphie
                  (45 TDAH / 40 contrôles CLINIQUES, tous avec un trouble psychiatrique).
  - "paper116"  : version utilisée dans l'article (lien Google Drive du README des
                  auteurs) = public85 + 31 témoins SAINS issus du dataset Psykose
                  (45 TDAH / 71 contrôles).
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = {
    "public85": ROOT / "data/raw/hyperaktiv",
    "paper116": ROOT / "data/raw/hyperaktiv_paper/extracted/hyperaktiv_with_controls",
}


def load_tsfresh_features(config: str):
    """Charge les caractéristiques tsfresh pré-calculées par les auteurs (features.csv)
    et le label TDAH, exactement comme predict_adhd.py.

    Retourne X (DataFrame indexé par ID patient, une ligne = un patient) et y (Series 0/1).
    """
    d = DATA_DIRS[config]
    X = pd.read_csv(d / "features.csv", sep=";").sort_values("ID").fillna(0)
    Y = pd.read_csv(d / "patient_info.csv", sep=";").sort_values("ID")
    X = X.rename(columns=lambda c: re.sub('[",]', "", c))  # comme l'original
    Y = Y[Y["ID"].isin(X["ID"])]
    X = X[X["ID"].isin(Y["ID"])].set_index("ID")
    y = Y.set_index("ID")["ADHD"].loc[X.index]
    assert X.index.is_unique, "un patient = une ligne"
    return X, y
