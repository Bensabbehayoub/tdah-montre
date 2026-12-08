"""Protocole d'évaluation de l'article HYPERAKTIV, et métriques.

Protocole de l'article (predict_adhd.py + notebook des auteurs) :
  1. split stratifié train / test (30 % de test, comme le notebook = 35 patients sur 116) ;
  2. validation croisée stratifiée à 10 folds sur le train -> 10 modèles ;
     score "cv"   = score de chaque modèle sur son fold de validation ;
     score "test" = score de chacun des 10 modèles sur le test, moyenné.
Une ligne = un patient, donc aucun patient ne peut être à la fois en train et en test.
"""
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import TsfreshSelector


def scores(y_true, proba, threshold=0.5):
    """Métriques de classification. Un patient est prédit TDAH si proba > seuil
    (avec 0.5, c'est exactement le np.round de l'article : 0.5 -> classe 0)."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(proba) > threshold).astype(int)
    return {
        "ACC": metrics.accuracy_score(y_true, y_pred),
        "PREC": metrics.precision_score(y_true, y_pred, zero_division=0),
        "REC": metrics.recall_score(y_true, y_pred),
        "F1": metrics.f1_score(y_true, y_pred, zero_division=0),
        "MCC": metrics.matthews_corrcoef(y_true, y_pred),
        # L'AUC ne dépend pas du seuil ; non définie si la proba est constante.
        "AUC": metrics.roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5,
    }


def best_mcc_threshold(y_true, proba):
    """Seuil qui maximise le MCC sur des prédictions de VALIDATION (jamais le test).
    En cas d'égalité, on prend le seuil le plus proche de 0.5 (le moins extrême)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    mccs = np.array([metrics.matthews_corrcoef(y_true, (proba > t).astype(int)) for t in grid])
    best = np.flatnonzero(mccs == mccs.max())
    return float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]])


def inner_oof_proba(pipeline, X, y, seed, n_splits=5):
    """Probabilités "hors fold" sur le train d'un fold, par une CV interne.
    Le pipeline complet (sélection incluse) est ré-ajusté dans chaque sous-fold :
    les probabilités utilisées pour choisir le seuil sont donc honnêtes."""
    oof = np.zeros(len(y))
    inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in inner.split(X, y):
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    return oof


def run_article_protocol(X, y, make_pipe, seed, leaky, test_ratio=0.3, k_folds=10,
                         tune_threshold=False):
    """Applique le protocole de l'article et renvoie un DataFrame (une ligne par
    fold × split × variante de seuil).

    leaky=True  : reproduit l'article : sélection tsfresh + normalisation ajustées sur
                  TOUT le dataset avant le split (fuite), puis le modèle seul.
    leaky=False : la sélection et la normalisation font partie du pipeline -> apprises
                  sur le train de chaque fold uniquement.
    tune_threshold : ajoute la variante "seuil optimisé" (MCC) choisi par CV interne
                  sur le train du fold, puis appliqué tel quel à la validation et au test.
    """
    if leaky:
        prep = Pipeline([("select", TsfreshSelector()), ("scale", StandardScaler())])
        X = pd.DataFrame(prep.fit_transform(X, y), index=X.index)  # <- la fuite de l'article

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y)
    assert not set(x_train.index) & set(x_test.index), "fuite patient train/test"

    rows = []
    kfold = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(kfold.split(x_train, y_train)):
        x_tr, y_tr = x_train.iloc[tr], y_train.iloc[tr]
        x_va, y_va = x_train.iloc[va], y_train.iloc[va]
        model = make_pipe().fit(x_tr, y_tr)
        p_va, p_te = model.predict_proba(x_va)[:, 1], model.predict_proba(x_test)[:, 1]

        sel = model.named_steps.get("select")
        n_feat = len(sel.columns_) if sel is not None else X.shape[1]
        thresholds = {"0.5": 0.5}
        if tune_threshold:
            thresholds["opt_MCC"] = best_mcc_threshold(
                y_tr.values, inner_oof_proba(make_pipe(), x_tr, y_tr, seed))

        for variant, thr in thresholds.items():
            for split, yt, p in (("cv", y_va, p_va), ("test", y_test, p_te)):
                rows.append({"seed": seed, "fold": fold, "split": split, "threshold": variant,
                             "thr_value": thr, "n_features": n_feat, "n_test": len(yt),
                             **scores(yt, p, thr)})
    return pd.DataFrame(rows)


def summarize(df, by=("split", "model", "protocol", "threshold")):
    """Moyenne sur les folds DANS chaque graine (comme l'article), puis moyenne ±
    écart-type ENTRE les graines."""
    by = [c for c in by if c in df.columns]
    metric_cols = ["ACC", "PREC", "REC", "F1", "MCC", "AUC"]
    per_seed = df.groupby(by + ["seed"], sort=False)[metric_cols].mean()
    agg = per_seed.groupby(by, sort=False).agg(["mean", "std"]).round(3)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()
