"""Baseline officielle HYPERAKTIV, version SANS FUITE DE DONNÉES.

Identique à predict_adhd.py (mêmes caractéristiques tsfresh, mêmes modèles et
hyperparamètres, même split 80/20 stratifié + CV stratifiée 10 folds sur le
train, mêmes métriques), à UNE différence près :

  Dans l'original, `select_features` (tsfresh) et `StandardScaler` sont ajustés
  sur les 116 patients AVANT le split : les patients de test ont donc influencé
  le choix des caractéristiques -> fuite. Ici, la sélection et la normalisation
  sont apprises sur la partie entraînement de chaque fold uniquement, puis
  appliquées telles quelles aux données de validation et de test.

Si le test FDR de tsfresh ne retient aucune caractéristique sur un fold (aucun
signal univarié significatif), on garde toutes les caractéristiques : c'est
consigné dans la colonne n_features.

Une ligne = un patient, donc aucun patient ne peut être à la fois en train et
en test (vérifié par assertion).
"""
import argparse
import re
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tsfresh.feature_selection.selection import select_features
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("-x", "--x-file-path", required=True)
parser.add_argument("-y", "--y-file-path", required=True)
parser.add_argument("-o", "--output-file-path", default="results_noleak.csv")
parser.add_argument("-k", "--k-folds", type=int, default=10)
parser.add_argument("-t", "--test-ratio", type=float, default=0.20)
parser.add_argument("-s", "--random-seed", type=int, default=0)


def models(seed):
    """Mêmes modèles et hyperparamètres que l'original."""
    return {
        "Rand": (DummyClassifier, {"strategy": "uniform", "random_state": 0}),
        "Strat": (DummyClassifier, {"strategy": "stratified", "random_state": 0}),
        "Minor": (DummyClassifier, {"strategy": "constant", "random_state": 0, "constant": 1}),
        "Major": (DummyClassifier, {"strategy": "constant", "random_state": 0, "constant": 0}),
        "Prior": (DummyClassifier, {"strategy": "prior", "random_state": 0}),
        "LogReg": (LogisticRegression, {"penalty": "l2", "C": 1.0, "class_weight": "balanced",
                                        "random_state": 0, "solver": "liblinear"}),
        "RFC": (RandomForestClassifier, {"n_estimators": 1000, "max_features": "sqrt",
                                         "n_jobs": -1, "random_state": 0, "class_weight": "balanced"}),
        "XGB": (XGBClassifier, {"random_state": seed, "verbosity": 0, "objective": "binary:logistic"}),
        "GBM": (LGBMClassifier, {"random_state": seed, "verbosity": -1, "objective": "binary"}),
    }


def scores(y_proba, y_true):
    """Mêmes métriques que utils.py (seuil = np.round, donc 0.5 -> 0), + AUC."""
    y_pred = np.round(y_proba)
    out = {
        "ACC": metrics.accuracy_score(y_true, y_pred),
        "PREC": metrics.precision_score(y_true, y_pred, zero_division=0),
        "REC": metrics.recall_score(y_true, y_pred),
        "F1": metrics.f1_score(y_true, y_pred),
        "MCC": metrics.matthews_corrcoef(y_true, y_pred),
    }
    # L'AUC n'est pas définie si le modèle renvoie une probabilité constante.
    out["AUC"] = metrics.roc_auc_score(y_true, y_proba) if len(np.unique(y_proba)) > 1 else 0.5
    return out


def fit_preprocessing(x_tr, y_tr):
    """Sélection tsfresh + normalisation, apprises sur le TRAIN uniquement."""
    selected = select_features(x_tr, y_tr).columns.tolist()
    if not selected:  # aucun signal significatif après correction FDR
        selected = x_tr.columns.tolist()
    scaler = StandardScaler().fit(x_tr[selected])
    return lambda x: pd.DataFrame(scaler.transform(x[selected]), index=x.index, columns=selected), len(selected)


if __name__ == "__main__":
    args = parser.parse_args()

    # --- Chargement : identique à l'original -------------------------------
    X = pd.read_csv(args.x_file_path, sep=";").sort_values(by="ID").fillna(0)
    Y = pd.read_csv(args.y_file_path, sep=";").sort_values(by="ID")
    X = X.rename(columns=lambda c: re.sub('[",]', "", c))
    Y = Y[Y["ID"].isin(X["ID"])]
    X = X[X["ID"].isin(Y["ID"])].set_index("ID")
    Y = Y.set_index("ID")["ADHD"]

    # --- Même split que l'original (même graine -> mêmes patients de test) --
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=args.test_ratio, random_state=args.random_seed, stratify=Y)
    assert not set(x_train.index) & set(x_test.index), "fuite patient train/test"

    rows = []
    kfold = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.random_seed)
    for fold, (tr, va) in enumerate(kfold.split(x_train, y_train)):
        x_tr, x_va, y_tr, y_va = x_train.iloc[tr], x_train.iloc[va], y_train.iloc[tr], y_train.iloc[va]
        # Prétraitement appris sur le train du fold, une seule fois pour tous les modèles.
        transform, n_feat = fit_preprocessing(x_tr, y_tr)
        x_tr_t, x_va_t, x_te_t = transform(x_tr), transform(x_va), transform(x_test)

        for name, (cls, params) in models(args.random_seed).items():
            model = cls(**params).fit(x_tr_t, y_tr)
            for split, xs, ys in (("cv", x_va_t, y_va), ("test", x_te_t, y_test)):
                rows.append({"seed": args.random_seed, "fold": fold, "split": split, "model": name,
                             "n_features": n_feat, **scores(model.predict_proba(xs)[:, 1], ys.values)})

    pd.DataFrame(rows).to_csv(args.output_file_path, index=False)
    print(f"seed {args.random_seed}: {len(x_train)} train / {len(x_test)} test, "
          f"caracteristiques retenues par fold : {sorted(set(r['n_features'] for r in rows))}")
