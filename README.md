# Dashboard Interactif d'Analyse Climatique 🌍

Ce projet consiste en un tableau de bord interactif développé avec **Dash (Python)** permettant de visualiser, traiter et analyser des données climatiques complexes. Il s'inscrit dans le cadre d'un projet de migration et d'optimisation de pipelines de données statistiques de R vers Python.

##  Fonctionnalités
- **Pipeline de données optimisé** : Extraction et traitement automatique des flux climatiques issus du Copernicus Climate Data Store.
- **Visualisations dynamiques** : Graphiques temporels, cartes interactives et analyses statistiques des variables climatiques.
- **Interface intuitive** : Composants Dash fluides et design soigné via un habillage CSS sur mesure.

##  Technologies & Outils
- **Langage principal** : Python 3
- **Framework Web/Dashboard** : Dash (Plotly)
- **Traitement de données de masse** : Pandas, Xarray (gestion des formats NetCDF)
- **Stockage & Performance** : Fichiers `.parquet` optimisés pour des lectures et écritures rapides.

## Structure du Projet
```text
├── assets/
│   └── style (2).css       # Design et mise en page du dashboard
├── app.py                  # Script principal exécutant l'application Dash
├── prepare_data.py         # Pipeline d'extraction et de traitement des données
├── requirements.txt        # Dépendances et bibliothèques Python nécessaires
└── README.md               # Documentation du projet