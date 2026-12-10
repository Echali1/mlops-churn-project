# TP2 – Déploiement (FastAPI & Docker), Data Drift et CI/CD

Projet fil rouge : prédiction du churn client (suite du TP1).

## Ce qui a été mis en place

- `src/app.py` : API FastAPI avec deux routes, `GET /health` et `POST /predict`. Les données d'entrée sont validées par un schéma Pydantic.
- `models/production_model/` : le modèle `churn-predictor@production` (régression logistique du TP1) exporté avec `export_model.py`. Le registre `mlflow.db` venait d'un autre PC et pointait vers des chemins absolus (`C:/Users/proprietaire/...`), donc le modèle est chargé directement depuis le dossier du run `mlruns/1/c656860a.../artifacts/model`.
- `Dockerfile` + `.dockerignore` : image `churn-api:v1` (base `python:3.11-slim`), qui contient seulement le code de l'API et le modèle exporté. Le port 8080 étant déjà utilisé sur ma machine, le conteneur a été lancé avec `-p 8081:8000`.
- `src/monitor.py` : audit de dérive des données avec Evidently AI (`DataDriftPreset`).
- `tests/test_api.py` : 3 tests Pytest (healthcheck, prédiction risque élevé, rejet d'une entrée invalide).
- `.github/workflows/mlops-ci.yml` : pipeline GitHub Actions qui lance les tests puis le build Docker à chaque push. Le premier run a échoué car Python 3.9 n'est plus disponible sur `ubuntu-latest` (Ubuntu 26.04) ; le workflow et le Dockerfile sont passés en Python 3.11.

![API : prédiction client à risque](captures/03_predict_200.png)

![API : rejet d'une facture négative](captures/04_predict_422.png)

![Conteneur Docker : /health](captures/07_health_docker.png)

Petite correction par rapport à l'énoncé : avec la commande `pytest -v` seule, les tests plantaient avec `ModuleNotFoundError: No module named 'src'`. En effet, pytest n'ajoute pas automatiquement la racine du projet au `sys.path`. J'ai donc ajouté un fichier `pytest.ini` :

```ini
[pytest]
pythonpath = .
```

Avec ce fichier, `pytest -v` donne `3 passed` en local comme dans la CI.

## 1. Architecture de serving

**Rôle de la validation Pydantic.** Le schéma `ClientFeatures` sert de contrat entre l'API et ceux qui l'appellent. Il vérifie le type de chaque champ et ses bornes (ancienneté entre 0 et 120, facture > 0 et ≤ 500, etc.), ainsi que les valeurs autorisées pour `type_contrat`. Une requête invalide est refusée avec une erreur 422 avant même d'arriver au modèle. Sans cette étape, une facture négative ou un type de contrat inconnu irait jusqu'au pipeline scikit-learn. Dans le meilleur cas, on obtiendrait une erreur 500 peu claire. Dans le pire cas, le modèle renverrait une prédiction sans aucun sens, sans que personne ne s'en aperçoive (par exemple, le `OneHotEncoder` peut mal gérer une catégorie inconnue). On garde ainsi au modèle uniquement des données qui ressemblent à celles de l'entraînement, et l'appelant reçoit un message d'erreur clair.

**Pourquoi exporter le modèle au lieu d'utiliser `mlruns/`.** `mlruns/` est le registre d'expérimentation de la machine de développement. Il contient tous les runs, même ceux qu'on n'utilise pas, et ses fichiers `meta.yaml` enregistrent des chemins absolus vers le poste (`file:///Users/...`). Dans le conteneur (`/app`), ces chemins n'existent plus, donc le chargement via `models:/churn-predictor@production` échoue (`model_loaded: false`). Avec l'export, on récupère un dossier autonome (`MLmodel`, `model.pkl`, `requirements.txt`…) qui contient uniquement la version validée. L'image est plus légère, elle ne dépend plus de la machine sur laquelle on a fait l'entraînement, et on sait exactement quel modèle est en production. Ça permet aussi de bien séparer l'expérimentation (côté data scientist) du déploiement (côté ops). `mlruns/` et `data/` sont d'ailleurs exclus par le `.dockerignore`.

## 2. Analyse du Data Drift

La référence est `data/raw/churn.csv` (v2, 1500 clients) et les données de production sont `data/raw/churn_production_drifted.csv` (600 clients). Evidently détecte une dérive globale du dataset : **2 variables sur 4 en dérive**.

| Variable | Type | Test utilisé | Score | Dérive |
|---|---|---|---|---|
| `facture_mensuelle` | numérique | Wasserstein distance (normed) | 1.09 | **Oui** |
| `type_contrat` | catégorielle | Jensen-Shannon distance | 0.217 | **Oui** |
| `anciennete_mois` | numérique | Wasserstein distance (normed) | 0.031 | Non |
| `appels_sav` | numérique | Wasserstein distance (normed) | 0.034 | Non |

Ce résultat correspond à ce que fait le script `generate_data.py` en mode `drifted` : les factures sont augmentées de 35 % et les contrats « Mensuel » passent de 55 % à 80 %. L'ancienneté et les appels SAV ne sont pas modifiés et ne dérivent pas.

Sur les tests : Evidently choisit le test selon le type de variable et la taille des données. Au-delà de 1000 lignes dans la référence, ce qui est notre cas, il prend des **distances** : Wasserstein pour les variables numériques et Jensen-Shannon pour les catégorielles, avec un seuil de 0.1. Avec un petit échantillon (≤ 1000 lignes), il aurait choisi des **tests statistiques** avec une p-value < 0.05 : Kolmogorov-Smirnov pour les numériques et Chi² pour les catégorielles. Sur de gros volumes, ces tests détectent quasiment toujours une différence « significative », même si elle est minuscule. C'est pour ça qu'Evidently passe aux distances dans ce cas. La dérive globale est déclarée quand au moins 50 % des colonnes dérivent (ici 2/4).

![Résumé du rapport de drift](captures/10_drift_report.png)

![Détail par variable](captures/11_drift_table.png)

## 3. Boucle de rétroaction (Continuous Training)

Aujourd'hui, `monitor.py` se contente d'afficher une alerte. Pour fermer la boucle :

1. **Rendre la sortie de `monitor.py` exploitable par une machine** : terminer le script par un code de sortie (`sys.exit(1)` si `dataset_drift` vaut `True`) ou écrire `drift=true` dans `$GITHUB_OUTPUT`. Le pipeline peut alors prendre une décision à partir de ce résultat.
2. **Lancer le monitoring régulièrement** avec un workflow GitHub Actions planifié (`on: schedule` avec un cron, par exemple chaque nuit). On peut aussi le déclencher via `workflow_dispatch`/`repository_dispatch` quand un nouveau lot de données arrive.
3. **Si dérive → réentraînement** : un job conditionnel (`if: steps.monitor.outputs.drift == 'true'`) récupère les données avec `dvc pull`, ajoute les nouvelles données au dataset (`dvc add` → nouvelle version taguée), puis lance `src/train.py`. Le mieux serait de déclarer ces étapes dans un `dvc.yaml` pour pouvoir tout relancer avec `dvc repro`.
4. **Ne promouvoir le modèle que s'il est meilleur** : on compare les métriques du nouveau run (F1, ROC-AUC) à celles du modèle `@production` actuel. Si le nouveau modèle est meilleur, on l'enregistre comme nouvelle version dans le registre, on déplace l'alias `@production`, puis on refait l'export dans `models/production_model/`.
5. **Repasser par la CI existante** : le workflow ouvre une Pull Request (ou fait un commit) avec le nouveau modèle exporté. Ça déclenche `mlops-ci.yml`, donc les tests Pytest et le build Docker. On garde une validation humaine sur la PR avant de déployer.

Une limite pratique : pour que ça marche dans GitHub Actions, le remote DVC et le serveur MLflow ne peuvent pas rester en local (`/tmp/dvc-remote-storage`, `mlruns/`). Il faut un stockage distant (S3, GCS…) et un serveur de tracking MLflow accessible depuis la CI, avec les identifiants stockés dans les secrets GitHub.

## 4. Preuves de validation

Rapport `drift_report.html` :

![Rapport de data drift Evidently](captures/10_drift_report.png)

Pipeline GitHub Actions au vert (le run rouge est l'échec Python 3.9 corrigé ensuite) :

![Pipeline GitHub Actions](captures/14_ci_runs.png)

![Détail du run réussi](captures/15_ci_vert.png)

Le compte-rendu complet avec toutes les étapes est dans `compte_rendu_TP2.pdf`.
