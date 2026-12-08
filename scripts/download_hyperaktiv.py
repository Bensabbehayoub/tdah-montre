"""Télécharge le dataset HYPERAKTIV depuis OSF (https://osf.io/3agwr).

Utilise l'API publique d'OSF pour lister les fichiers, et saute ceux déjà
présents avec la bonne taille (le script peut donc être relancé sans risque).

Usage : python scripts/download_hyperaktiv.py [dossier_sortie]
"""
import sys
from pathlib import Path

import requests

API_ROOT = "https://api.osf.io/v2/nodes/3agwr/files/osfstorage/"


def list_folder(url):
    """Liste récursive (avec pagination) des fichiers d'un dossier OSF."""
    while url:
        page = requests.get(url, timeout=60).json()
        for item in page["data"]:
            yield item
        url = page["links"].get("next")


def download(item, dest: Path):
    size = item["attributes"]["size"]
    if dest.exists() and dest.stat().st_size == size:
        return False  # déjà téléchargé
    with requests.get(item["links"]["download"], stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
        tmp.replace(dest)  # écriture atomique : pas de fichier tronqué
    return True


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in list_folder(API_ROOT):
        name = item["attributes"]["name"]
        if item["attributes"]["kind"] == "folder":
            sub = out_dir / name
            sub.mkdir(exist_ok=True)
            url = item["relationships"]["files"]["links"]["related"]["href"]
            n_new = sum(download(f, sub / f["attributes"]["name"]) for f in list_folder(url))
            print(f"{name}: {len(list(sub.glob('*.csv')))} fichiers ({n_new} nouveaux)", flush=True)
        else:
            download(item, out_dir / name)
            print(f"{name}: ok", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/hyperaktiv"))
