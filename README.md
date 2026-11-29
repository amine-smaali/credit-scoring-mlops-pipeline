# MLOps Credit Scoring — Cycle de vie complet d'un modèle

Projet MLOps de bout en bout : entraînement reproductible, suivi des expériences, API d'inférence, tests automatisés, conteneurisation, CI/CD et surveillance de la dérive des données.

## Arborescence du projet

- `data/credit_scoring.csv` : jeu de données d'entraînement (1 500 clients).
- `data/production_requests.csv` : échantillon de requêtes en production présentant une dérive (Data Drift).
- `params.yaml` : fichier centralisé des hyperparamètres et configurations.
- `src/train.py` : pipeline d'entraînement reproductible avec tracking MLflow et Model Registry.
- `src/app.py` : API REST FastAPI avec validation Pydantic pour l'inférence temps réel.
- `src/monitor.py` : audit de Data Drift avec Evidently AI.
- `src/watch_data.py` : **ajout personnel** — surveille le CSV et relance l'entraînement automatiquement à chaque modification des données.
- `tests/test_pipeline.py` : tests automatisés (schéma des données, qualité du modèle, API).
- `Dockerfile` : conteneurisation de l'API de prédiction.
- `pytest.ini` : configuration de pytest (chemin des imports).
- `.github/workflows/mlops_ci.yml` : pipeline CI/CD GitHub Actions (tests + entraînement, puis build et publication de l'image Docker).

## Prérequis

- Python 3.11
- Git
- Docker (optionnel)

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Sous Windows : .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Utilisation

**1. Entraîner le modèle et suivre les expériences (MLflow)**
```bash
python -m src.train
mlflow ui --port 5000           # http://127.0.0.1:5000
```
Le modèle est enregistré dans le Model Registry sous le nom `CreditRiskModel` (une nouvelle version à chaque entraînement).

**2. Lancer l'API**
```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```
Documentation interactive (Swagger) : http://127.0.0.1:8000/docs

Exemple de requête sur `POST /predict` :
```json
{
  "age": 29,
  "annual_income": 32000.0,
  "loan_amount": 18000.0,
  "credit_history_years": 2,
  "debt_to_income_ratio": 0.56,
  "num_open_accounts": 6,
  "late_payments": 2
}
```
Les valeurs invalides (par exemple `age` = 15) sont rejetées avec une erreur HTTP 422.

**3. Lancer les tests**
```bash
pytest -v tests/
```

**4. Conteneuriser avec Docker**
```bash
docker build -t credit-scoring-api:1.0 .
docker run -d --name scoring-service -p 8080:8000 credit-scoring-api:1.0
curl http://127.0.0.1:8080/health
```

**5. Générer le rapport de dérive des données**
```bash
python -m src.monitor
```
Le rapport est écrit dans `reports/data_drift_report.html`.

## Réentraînement automatique à chaque changement des données

Le script `src/watch_data.py` surveille `data/credit_scoring.csv`. Dès que le fichier est modifié, il relance `train_pipeline`, ce qui régénère le modèle et enregistre un nouveau run dans MLflow. L'API recharge le modèle à chaque requête : les prédictions suivent donc immédiatement les nouvelles données, sans redémarrage.

```bash
# Terminal 1 : API
uvicorn src.app:app --host 0.0.0.0 --port 8001
# Terminal 2 : surveillance des données
python -m src.watch_data
```
Démonstration : une même requête de prédiction renvoie une probabilité de défaut différente avant et après la modification du CSV, sans intervention manuelle.

## Pipeline CI/CD (GitHub Actions)

À chaque push sur `main` (ou à la demande), le workflow `.github/workflows/mlops_ci.yml` exécute deux jobs :

1. **test-and-train** : installation des dépendances, puis exécution de pytest (qualité des données, entraînement avec seuil ROC-AUC ≥ 0,70, tests de l'API).
2. **build-and-push** : si les tests réussissent, construction de l'image Docker (le modèle est réentraîné sur les données courantes) et publication sur GitHub Container Registry.

Ainsi, une modification du code ou des données déclenche automatiquement le test, le réentraînement et la construction d'une nouvelle image.

## Résultats

- **Modèle** : RandomForest dans un `Pipeline` scikit-learn (StandardScaler + classifieur), ROC-AUC = XX, F1-score = XX.
- **Dérive des données** : le rapport Evidently détecte un Dataset Drift, avec 7 variables sur 7 en dérive (100 %). Les trois variables les plus touchées sont `late_payments`, `credit_history_years` et `age` : les demandeurs récents sont plus jeunes, avec un historique de crédit plus court et davantage d'incidents de paiement.
- **Décision MLOps** : la dérive dépasse largement le seuil de 30 %. En production, un orchestrateur (Airflow, Prefect ou GitHub Actions planifié) déclencherait la collecte de nouveaux labels, le réentraînement, la validation dans MLflow, puis le redéploiement.
