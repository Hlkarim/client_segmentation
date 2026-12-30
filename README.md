# client_segmentation

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Segmentation client et prédiction de churn à 90 jours sur **Online Retail II** avec **PySpark / Spark MLlib** (sans `scikit-learn`).

## Approche retenue (mixte)

1. **Nettoyage & préparation (`dataset.py`)** : nettoyage des transactions (776 830 lignes) et extraction séparée des annulations/retours `C*` (17 592 lignes) vers Parquet.
2. **Variables temporelles à fenêtres glissantes (`features.py`)** : 22 variables RFM, dynamiques, diversité produit, temporalité et annulations (`cancellation_rate`, `returned_amount`), calculées sur une fenêtre historique stricte de 365 jours (`TRAIN_CUTOFFS` = `2010-12-01`, `2011-01-30`, `2011-03-31`, `2011-05-30` → 17 103 snapshots ; `TEST_CUTOFF` = `2011-09-10` → 4 306 clients, zéro fuite temporelle).
3. **Stage 1 — Segmentation client (`modeling/train.py`)** : baseline RFM par quantiles vs `KMeans` (k=3..6, stabilité multi-graines) vs `GaussianMixture` (probabilités souples). Meilleur clustering : **`KMeans` k=4** (silhouette test **0,3889** vs 0,1191 pour la baseline RFM).
4. **Stage 2 — Prédiction de churn à 90 jours (`modeling/train.py`)** : `Pipeline` + `CrossValidator` (3 folds) comparant `Baseline_Majority`, `Baseline_Recency90d`, `LogisticRegression`, `RandomForestClassifier` et `GBTClassifier`, plus étude d'ablation avec les variables de clusters (`+Clusters`). Meilleur modèle : **`RandomForest`** (ROC-AUC **0,7714**, PR-AUC **0,7286**, Recall **0,9387**, 25,7 s).
5. **Visualisations & analyse métier (`plots.py`)** : courbes ROC, comparaison des modèles, importances de variables, sélection du nombre de clusters et chiffre d'affaires à risque par segment (`Σ P(churn) × Montant`).

## Environnement requis

- Python `~=3.12`
- [`uv`](https://docs.astral.sh/uv/)
- **Java 21** (Temurin recommandé pour PySpark 4.3)
- Jeu brut placé dans `data/raw/online_retail_II.csv` (source : UCI `Online Retail II` / Kaggle `mashlyn/online-retail-ii-uci`).

## Relancer le projet

```bash
# 1. Installer les dépendances
make requirements

# 2. Exécuter le pipeline complet (nettoyage -> features -> entraînement -> figures)
make pipeline

# Ou étape par étape :
make data        # Nettoyage transactions + annulations vers data/interim/
make features    # Fenêtres glissantes -> data/processed/customer_features.parquet
make train       # Segmentation + CV churn -> models/ et reports/
make predict     # Inférence bout-en-bout -> data/processed/predictions.parquet
make plots       # Figures PNG -> reports/figures/

# 3. Tests unitaires PySpark et lint
make test
make lint
```

## Organisation du dépôt

```
├── Makefile                      <- Commandes de relance (data, features, train, predict, plots, test)
├── pyproject.toml / uv.lock      <- Dépendances Python gérées par uv
├── data/
│   ├── raw/                      <- CSV brut (ignoré par Git)
│   ├── interim/                  <- transactions_clean.parquet, cancellations_clean.parquet
│   └── processed/                <- customer_features.parquet, test_predictions.parquet
├── models/                       <- Pipelines Spark MLlib sauvegardés (clustering + churn)
├── notebooks/                    <- Exploration et visualisation uniquement
├── reports/
│   ├── *.csv / *.json            <- Métriques, courbes ROC, importances, analyse par segment
│   └── figures/                  <- Figures PNG prêtes pour le rapport et la soutenance
├── tests/test_data.py            <- Tests PySpark (nettoyage & absence de fuite temporelle)
└── clients_segmentation/
    ├── config.py
    ├── spark_session.py          <- Session Spark (SPARK_MASTER, SPARK_DRIVER_MEMORY=4g)
    ├── dataset.py
    ├── features.py
    ├── plots.py
    └── modeling/
        ├── train.py
        └── predict.py
```
