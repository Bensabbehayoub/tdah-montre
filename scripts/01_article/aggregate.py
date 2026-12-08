"""Agrège les sorties texte de predict_adhd.py (une par graine) en un CSV
moyenne ± écart-type.  Usage : python aggregate.py <prefixe> <sortie.csv>
ex. : python scripts/01_article/aggregate.py results/raw/a1_official/paper116 results/tables/A1_official_paper116.csv
"""
import glob
import sys

import pandas as pd


def parse(path):
    rows, section = [], None
    for line in open(path):
        line = line.strip()
        if line.startswith("***"):
            section = "cv" if "CROSS" in line else "test"
        elif line and not line.startswith("MODEL"):
            name, *vals = line.split()
            rows.append([section, name, *map(float, vals)])
    return pd.DataFrame(rows, columns=["split", "model", "ACC", "PREC", "REC", "F1", "MCC"])


prefix, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{prefix}_seed*.txt"))
df = pd.concat([parse(f).assign(seed=i) for i, f in enumerate(files)])
agg = df.groupby(["split", "model"], sort=False)[["F1", "MCC", "ACC"]].agg(["mean", "std"]).round(3)
agg.columns = [f"{m}_{s}" for m, s in agg.columns]
agg.to_csv(out)
print(f"{len(files)} graines\n", agg.to_string())
