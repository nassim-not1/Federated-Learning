# D4 — Federated Learning for IoT Healthcare

## Présentation

Ce projet vise à développer un système d'apprentissage fédéré pour les objets connectés de santé, en utilisant Flower et PyTorch.

L'objectif est d'entraîner un modèle global à partir de plusieurs clients distribués, sans centraliser leurs données locales.

## Technologies

- Python 3.11
- Flower — Message API
- PyTorch CPU
- NumPy
- Git et GitHub

## Fonctionnalités implémentées

- Algorithmes FedAvg et FedProx.
- Distribution IID et non-IID des données.
- Configuration dynamique des hyperparamètres.
- Simulation des défaillances des clients.
- Évaluation centralisée et fédérée.
- Mesure du volume logique des communications.
- Export des métriques en CSV et JSON.
- Sauvegarde et chargement du modèle global.
- Automatisation des campagnes expérimentales.

## Architecture actuelle

| Fichier | Responsabilité |
|---|---|
| d4/server_app.py | Orchestration du serveur Flower |
| d4/client_app.py | Gestion des clients Flower |
| d4/data.py | Génération des données artificielles |
| d4/model.py | Architecture du modèle PyTorch |
| d4/train.py | Entraînement et évaluation |
| d4/communication.py | Monitoring des communications |
| d4/metrics.py | Collecte et export des métriques |
| d4/checkpoint.py | Persistance du modèle global |
| run_experiments.py | Automatisation des expériences |
| test_checkpoint.py | Vérification manuelle du modèle sauvegardé |
| pyproject.toml | Configuration et dépendances |

## Installation

Cloner le dépôt :

```
git clone https://github.com/nassim-not1/Federated-Learning.git
cd Federated-Learning
```

Créer et activer un environnement virtuel sous Windows PowerShell :

```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

## Configuration de Flower

Utiliser `flwr config list` pour localiser le fichier de configuration Flower.

Ajouter le profil suivant dans le fichier config.toml :

```
[superlink.local-deployment]
address = "127.0.0.1:8000"
insecure = true
```

Le mode insecure est réservé aux expérimentations locales.

## Exécution

Activer l'environnement virtuel dans chacun des quatre terminaux.

Terminal 1 — SuperLink :

```
flower-superlink --insecure --disable-runtime-dependency-installation
```

Terminal 2 — SuperNode 0 :

```
flower-supernode --insecure --superlink 127.0.0.1:8000 --host 127.0.0.1 --port 9094 --node-config "partition-id=0"
```

Terminal 3 — SuperNode 1 :

```
flower-supernode --insecure --superlink 127.0.0.1:8000 --host 127.0.0.1 --port 9095 --node-config "partition-id=1"
```

Terminal 4 — Lancement d'une expérience :

```
flwr run . local-deployment --stream
```

## Automatisation des expériences

Campagne rapide :

```
python run_experiments.py --quick --rounds 2
```

Campagne complète :

```
python run_experiments.py --rounds 3
```

## Stockage des résultats

Par défaut, les résultats sont enregistrés dans le dossier personnel de l'utilisateur.

- d4-results/ : métriques CSV, JSON et résumés des campagnes.
- d4-checkpoints/ : modèles globaux sauvegardés au format .pth.

Les fichiers générés ne sont pas versionnés dans Git.

## Répartition des responsabilités

| Membre | Domaine |
|---|---|
| Nassim | Apprentissage fédéré, confidentialité, métriques et automatisation |
| Mohammed | Dataset UCI HAR, partitionnement et modèle Machine Learning |
| Ayoub | Docker, MQTT, Node-RED, InfluxDB et Grafana |

## Perspectives

- Refactoring de l'architecture.
- Tests automatisés de non-régression.
- Intégration du dataset UCI HAR.
- Confidentialité différentielle avec Opacus.
- Suivi du budget de confidentialité epsilon et delta.
- Validation avec dix clients.
- Publication des métriques via MQTT.
- Intégration de l'infrastructure Docker.

## État du projet

Prototype expérimental en cours de restructuration.

La version actuelle utilise des données artificielles. Elle n'est pas destinée à une utilisation clinique ou à un déploiement en production.