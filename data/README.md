# Données

Les données ne sont pas versionnées (licence des auteurs + données de santé).
Elles sont publiques et se téléchargent en deux commandes.

## 1. HYPERAKTIV, version publique (85 patients avec actigraphie)

Source : <https://osf.io/3agwr> (Hicks et al., MMSys 2021).

```bash
python scripts/download_hyperaktiv.py data/raw/hyperaktiv
```

Contenu attendu dans `data/raw/hyperaktiv/` :

| Fichier | Contenu |
|---|---|
| `patient_info.csv` | 103 patients : âge, sexe, diagnostic (`ADHD` = 1 TDAH, 0 contrôle clinique), questionnaires |
| `features.csv` | 787 caractéristiques tsfresh pré-calculées par les auteurs, une ligne par patient |
| `activity_data/` | 85 fichiers d'actigraphie, 1 mesure par minute (`TIMESTAMP;ACTIVITY`) |
| `hrv_data/` | 80 fichiers d'intervalles entre battements cardiaques (ms) |
| `CPT_II_ConnersContinuousPerformanceTest.csv` | test neuropsychologique (non utilisé) |

## 2. HYPERAKTIV, version de l'article (116 patients)

Les expériences de l'article ajoutent 31 témoins **sains** issus du dataset Psykose.
Les auteurs fournissent cette version via le lien Google Drive de leur README
(<https://github.com/simula/hyperaktiv>) :

```bash
mkdir -p data/raw/hyperaktiv_paper
curl -L -o data/raw/hyperaktiv_paper/paper_version.zip \
  "https://drive.usercontent.google.com/download?id=1z7TX3XO0yRcS4kylrhy91jFaK6kqZjq0&export=download&confirm=t"
unzip data/raw/hyperaktiv_paper/paper_version.zip -d data/raw/hyperaktiv_paper/extracted
```

Résultat attendu : `data/raw/hyperaktiv_paper/extracted/hyperaktiv_with_controls/`
(`patient_info.csv` à 134 lignes, `features.csv`, `activity_data/` à 116 fichiers).

## 3. Code des auteurs (référence)

```bash
git clone https://github.com/simula/hyperaktiv data/raw/hyperaktiv_code
```

Une copie des deux scripts nécessaires, avec deux correctifs de compatibilité
signalés par `PATCH`, est déjà dans `scripts/01_article/`.
