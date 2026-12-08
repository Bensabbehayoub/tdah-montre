"""Étape 2 : TabPFN vs régression logistique de l'article, mêmes caractéristiques
tsfresh, même split (30 % test par défaut, 20 % comme l'article avec --test-ratio 0.2),
mêmes 10 folds.

Pour chaque (dataset, protocole, modèle, graine) on écrit un CSV dans
results/raw/step2/ ; un calcul déjà fait est sauté (le script peut être relancé).

Usage :
  python scripts/02_tabpfn.py --configs paper116 public85 --seeds 0 1 2 3 4
  python scripts/02_tabpfn.py --configs paper116 --protocols article_leaky --seeds 0 --test-ratio 0.2
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.evaluate import run_article_protocol, summarize  # noqa: E402
from src.models import make_pipeline  # noqa: E402
from src.preprocessing import load_tsfresh_features  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--configs", nargs="+", default=["paper116", "public85"])
parser.add_argument("--protocols", nargs="+", default=["article_leaky", "no_leak"])
parser.add_argument("--models", nargs="+", default=["LR_article", "TabPFN"])
parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
parser.add_argument("--test-ratio", type=float, default=0.3, help="part des patients en test")
parser.add_argument("--no-threshold", action="store_true", help="sans la version 2 (seuil optimisé)")

if __name__ == "__main__":
    args = parser.parse_args()
    # 30 % : results/raw/step2 ; autre ratio (ex. 20 %) : results/raw/step2_test20
    suffix = "" if args.test_ratio == 0.3 else f"_test{round(args.test_ratio * 100)}"
    OUT = ROOT / f"results/raw/step2{suffix}"
    OUT.mkdir(parents=True, exist_ok=True)
    for config in args.configs:
        X, y = load_tsfresh_features(config)
        for protocol in args.protocols:
            for model in args.models:
                for seed in args.seeds:
                    f = OUT / f"{config}__{protocol}__{model}__seed{seed}.csv"
                    if f.exists():
                        continue
                    t0 = time.time()
                    leaky = protocol == "article_leaky"
                    df = run_article_protocol(
                        X, y, lambda: make_pipeline(model, select_in_fold=not leaky),
                        seed=seed, leaky=leaky, test_ratio=args.test_ratio, tune_threshold=not args.no_threshold)
                    df = df.assign(config=config, protocol=protocol, model=model)
                    df.to_csv(f, index=False)
                    t = df[(df.split == "test") & (df.threshold == "0.5")][["F1", "MCC"]].mean()
                    print(f"{config:9s} {protocol:13s} {model:10s} seed {seed}: "
                          f"test F1={t.F1:.2f} MCC={t.MCC:.2f}  ({time.time() - t0:.0f} s)", flush=True)

    # Agrégation de tout ce qui a été calculé
    allruns = pd.concat(pd.read_csv(f) for f in OUT.glob("*.csv"))
    summary = summarize(allruns, by=("config", "protocol", "model", "threshold", "split"))
    summary.to_csv(ROOT / f"results/tables/step2_tabpfn_summary{suffix}.csv", index=False)
    print(summary[summary.split == "test"].to_string(index=False))
