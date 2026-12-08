# Détection du TDAH à partir de l'actigraphie (montre connectée)

Premiers travaux d'un projet visant à **détecter et mesurer l'hyperactivité chez l'enfant (TDAH)
à partir des capteurs d'une montre connectée**, avec un modèle assez léger pour tourner
directement sur la montre.

Faute de jeu de données public associant enfants TDAH et montre connectée, ce dépôt part de
**HYPERAKTIV** (Simula, 2021) : actigraphie au poignet (1 mesure par minute, environ une semaine)
et fréquence cardiaque, chez des adultes TDAH et des contrôles cliniques.

📄 **Rapport (3 pages) :** [`rapport/rapport_tdah.pdf`](rapport/rapport_tdah.pdf)

## Ce qui a été fait

```mermaid
flowchart LR
    D[(HYPERAKTIV<br/>actigraphie)] --> F[787 caractéristiques<br/>tsfresh des auteurs]
    F --> E1[Étape 1<br/>reproduire l'article]
    F --> E2[Étape 2<br/>TabPFN vs régression logistique]
    E1 --> R[results/ + rapport PDF]
    E2 --> R
```

1. **Reproduire l'article** (Hicks et al., MMSys 2021) avec le code officiel des auteurs.
2. **Corriger le protocole** : la sélection des caractéristiques et la normalisation sont apprises
   dans chaque fold d'entraînement, et non sur tout le jeu de données.
3. **Tester TabPFN v2** (Hollmann et al., *Nature* 2025), un modèle pré-entraîné pour les petits
   jeux tabulaires, contre la régression logistique de l'article, avec seuil 0,5 et avec un seuil
   optimisé (MCC) choisi par validation interne, jamais sur le test.

## Résultats

### Étape 1 : la reproduction est exacte

Partie test, 116 patients, 20 % de test (24 patients), graine 0 : réglage de l'article.

| Modèle | Article (Acc / Préc / Rappel / F1 / MCC) | Ce dépôt |
|---|---|---|
| Régression logistique | 0,71 / 0,58 / 0,82 / 0,68 / **0,46** | 0,71 / 0,58 / 0,82 / 0,68 / **0,46** |
| LightGBM | 0,70 / 0,60 / 0,67 / 0,63 / 0,39 | 0,70 / 0,60 / 0,67 / 0,63 / 0,39 |
| Random Forest | 0,72 / 0,60 / 0,76 / 0,67 / 0,44 | 0,70 / 0,58 / 0,80 / 0,67 / 0,43 |
| XGBoost | 0,71 / 0,61 / 0,67 / 0,63 / 0,40 | 0,73 / 0,63 / 0,67 / 0,65 / 0,43 |

RF et XGBoost diffèrent d'environ un patient sur 24 (versions de bibliothèques de 2021 vs 2026).

**Trois constats :**

- **Le score dépend beaucoup du découpage.** Sur 5 graines, le MCC de la même régression logistique
  varie de 0,21 à 0,66.
- **Il y a une fuite de données dans le code d'origine.** La sélection tsfresh et la normalisation
  sont ajustées sur les 116 patients *avant* la séparation train/test
  ([`predict_adhd.py`, lignes 79–84](scripts/01_article/predict_adhd.py)).
- **Les témoins sains facilitent la tâche.** L'article ajoute 31 témoins *sains* aux 85 patients
  publics. Sur les 85 patients publics seuls (TDAH contre autres troubles psychiatriques), aucune
  caractéristique ne passe la correction FDR, et tous les modèles sont au niveau du hasard
  (MCC ≈ 0, AUC ≈ 0,5).

### Étape 2 : TabPFN contre la régression logistique de l'article

<!-- RESULTATS_ETAPE2 -->
Partie test, 30 % de test (35 patients sur 116, 26 sur 85), moyenne ± écart-type sur 5 graines × 10 folds.

| Cadre | Seuil | Modèle | Accuracy | Précision | Rappel | F1 | MCC | AUC |
|---|---|---|---|---|---|---|---|---|
| 116 patients · protocole de l'article | 0,5 | LR (article) | 0,65 ± 0,08 | 0,56 ± 0,08 | 0,66 ± 0,08 | 0,60 ± 0,06 | 0,30 ± 0,14 | 0,73 ± 0,06 |
| 116 patients · protocole de l'article | 0,5 | TabPFN v2 | 0,65 ± 0,05 | 0,59 ± 0,09 | 0,55 ± 0,06 | 0,56 ± 0,02 | 0,28 ± 0,09 | 0,75 ± 0,07 |
| 116 patients · protocole de l'article | optimisé | LR (article) | 0,64 ± 0,06 | 0,55 ± 0,08 | 0,80 ± 0,09 | 0,62 ± 0,05 | 0,37 ± 0,09 | 0,73 ± 0,06 |
| 116 patients · protocole de l'article | optimisé | TabPFN v2 | 0,65 ± 0,09 | 0,54 ± 0,08 | 0,90 ± 0,07 | 0,67 ± 0,07 | 0,41 ± 0,15 | 0,75 ± 0,07 |
| 116 patients · sans fuite | 0,5 | LR (article) | 0,64 ± 0,02 | 0,54 ± 0,03 | 0,72 ± 0,13 | 0,61 ± 0,04 | 0,31 ± 0,04 | 0,70 ± 0,03 |
| 116 patients · sans fuite | 0,5 | TabPFN v2 | 0,63 ± 0,03 | 0,54 ± 0,04 | 0,55 ± 0,15 | 0,53 ± 0,08 | 0,23 ± 0,06 | 0,71 ± 0,03 |
| 116 patients · sans fuite | optimisé | LR (article) | 0,61 ± 0,03 | 0,51 ± 0,03 | 0,87 ± 0,12 | 0,63 ± 0,03 | 0,34 ± 0,04 | 0,70 ± 0,03 |
| 116 patients · sans fuite | optimisé | TabPFN v2 | 0,62 ± 0,04 | 0,53 ± 0,04 | 0,83 ± 0,19 | 0,62 ± 0,07 | 0,35 ± 0,06 | 0,71 ± 0,03 |
| 85 patients publics · sans fuite | 0,5 | LR (article) | 0,46 ± 0,07 | 0,50 ± 0,06 | 0,51 ± 0,06 | 0,50 ± 0,03 | −0,11 ± 0,16 | 0,47 ± 0,05 |
| 85 patients publics · sans fuite | 0,5 | TabPFN v2 | 0,54 ± 0,03 | 0,56 ± 0,02 | 0,69 ± 0,07 | 0,61 ± 0,04 | 0,05 ± 0,06 | 0,53 ± 0,03 |
| 85 patients publics · sans fuite | optimisé | LR (article) | 0,49 ± 0,04 | 0,53 ± 0,03 | 0,55 ± 0,13 | 0,51 ± 0,08 | −0,04 ± 0,09 | 0,47 ± 0,05 |
| 85 patients publics · sans fuite | optimisé | TabPFN v2 | 0,52 ± 0,01 | 0,53 ± 0,05 | 0,61 ± 0,10 | 0,54 ± 0,06 | 0,02 ± 0,02 | 0,53 ± 0,03 |

Avec 30 % de test, mon meilleur résultat moyen est un MCC de 0,41 ± 0,15 (TabPFN, seuil optimisé), ce qui reste en dessous du MCC de 0,46 publié. Les deux chiffres ne se comparent pas directement : l'article rapporte un seul découpage, alors que je moyenne 5 graines (sur le réglage de l'article, 20 % de test, voir la section 3 bis). À seuil optimisé égal, TabPFN obtient en MCC protocole de l'article : 0,41 contre 0,37 ; 116 patients sans fuite : 0,35 contre 0,34 ; 85 patients publics : 0,02 contre −0,04 (TabPFN contre régression logistique). Ces écarts ne dépassent pas la variation d'une graine à l'autre : avec ces caractéristiques et si peu de patients, le modèle le plus récent ne fait pas nettement mieux qu'une régression logistique, comme l'annonce la littérature. Optimiser le seuil de décision apporte en moyenne 0,06 de MCC, contre 0,04 d'écart moyen entre les deux modèles. Sur la question réellement visée, TDAH contre autres patients psychiatriques (85 patients publics, sans fuite), les MCC sont de −0,04 et 0,02 (AUC 0,47 et 0,53) : l'actigraphie résumée par tsfresh ne suffit pas à distinguer le TDAH des autres troubles. C'est la principale limite à lever, d'où les pistes ci-dessous.

**Sur le réglage exact de l'article** (20 % de test, protocole des auteurs ; graine 0 = découpage publié, puis moyenne ± écart-type sur 5 graines) :

| Modèle | MCC graine 0 | MCC moyen | AUC moyenne | F1 moyen |
|---|---|---|---|---|
| Article, LR (publié) | 0,46 | — | — | — |
| LR (article), seuil 0,5 | 0,46 | 0,39 ± 0,18 | 0,77 ± 0,08 | 0,64 ± 0,11 |
| TabPFN v2, seuil 0,5 | 0,50 | 0,35 ± 0,17 | 0,78 ± 0,09 | 0,60 ± 0,10 |
| LR (article), seuil optimisé | 0,43 | 0,43 ± 0,13 | 0,77 ± 0,08 | 0,65 ± 0,08 |
| TabPFN v2, seuil optimisé | 0,45 | 0,45 ± 0,13 | 0,78 ± 0,09 | 0,66 ± 0,07 |

Sur ce réglage, ma régression logistique retrouve le MCC publié sur la graine 0 (0,46), ce qui valide la comparaison. Au seuil 0,5, TabPFN obtient un MCC moyen de 0,35 contre 0,39 et fait mieux sur 2 graines sur 5. Au seuil optimisé, TabPFN obtient un MCC moyen de 0,45 contre 0,43 et fait mieux sur 5 graines sur 5. Son AUC est plus haute sur 4 graines sur 5 (0,78 contre 0,77 en moyenne). Le 0,50 de TabPFN sur la graine 0 était donc en partie un découpage favorable. Les écarts entre les deux modèles restent petits devant la variation d'une graine à l'autre (MCC de la régression logistique de 0,21 à 0,66) : TabPFN fait au moins aussi bien que le modèle publié, sans le dépasser nettement.
<!-- /RESULTATS_ETAPE2 -->

![MCC par modèle et par protocole](results/figures/mcc_comparison.png)

## Structure du dépôt

```
data/                 données (non versionnées) — voir data/README.md
src/
  preprocessing.py    chargement des caractéristiques et des labels
  features.py         sélection tsfresh apprise dans chaque fold (sans fuite)
  models.py           régression logistique de l'article, TabPFN v2
  evaluate.py         protocole de l'article, métriques, seuil optimisé
scripts/
  download_hyperaktiv.py   téléchargement depuis OSF
  01_article/              code officiel des auteurs (+ 2 correctifs de compatibilité) et version sans fuite
  02_tabpfn.py             étape 2
results/
  raw/                résultats bruts par graine et par fold
  tables/             tableaux agrégés (CSV)
  figures/            figures
rapport/              rapport PDF
```

## Reproduire

```bash
python -m venv .venv && .venv/Scripts/activate      # Python 3.11
pip install -r requirements.txt
# télécharger les données : voir data/README.md

# Étape 1 : script officiel (réglage de l'article : 20 % de test, graine 0)
cd scripts/01_article
python predict_adhd.py -x ../../data/raw/hyperaktiv_paper/extracted/hyperaktiv_with_controls/features.csv \
                       -y ../../data/raw/hyperaktiv_paper/extracted/hyperaktiv_with_controls/patient_info.csv \
                       -o resultats.txt -s 0
cd ../..

# Étape 2 : environ 4 h sur CPU (les résultats sont sauvegardés graine par graine,
# un calcul interrompu reprend où il s'était arrêté)
python scripts/02_tabpfn.py --configs paper116 --protocols article_leaky no_leak
python scripts/02_tabpfn.py --configs public85 --protocols no_leak
# Réglage exact de l'article (20 % de test), graines 0 à 4 -> results/raw/step2_test20/
python scripts/02_tabpfn.py --configs paper116 --protocols article_leaky --test-ratio 0.2
# -> results/raw/step2/ (par graine et par fold) et results/tables/step2_tabpfn_summary.csv
```

Aucun GPU n'est nécessaire. Toutes les graines sont fixées. TabPFN v2 se télécharge sans compte
(les versions ≥ 2.5 exigent une licence).

## Limites

- Adultes et non enfants.
- Petit échantillon : 85 à 116 patients.
- Contrôles cliniques.
- Test officiel de 24 patients seulement.
- Actigraphe médical, et non montre grand public.

## Suite envisagée

- **Fréquence cardiaque :** exploiter la variabilité (RMSSD, SDNN, LF/HF), disponible dans le jeu
  de données mais inutilisée jusqu'ici.
- **Caractéristiques circadiennes :** IS/IV, amplitude relative, M10/L5, activité par plages
  horaires.
- **Évaluation plus robuste :** validation croisée répétée, intervalles de confiance par
  bootstrap, test de permutation.
- **Côté montre :** reconnaissance d'activité sur WISDM (accéléromètre et gyroscope de montre),
  puis CNN 1D léger quantifié en TensorFlow Lite int8.

## Références

- S. A. Hicks et al., *HYPERAKTIV: An Activity Dataset from Patients with Attention-Deficit/Hyperactivity
  Disorder (ADHD)*, ACM MMSys 2021. Données : <https://osf.io/3agwr>, code : <https://github.com/simula/hyperaktiv>.
- N. Hollmann et al., *Accurate predictions on small data with a tabular foundation model*, Nature 2025.
