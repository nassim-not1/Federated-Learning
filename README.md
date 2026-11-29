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

| Package ou fichier | Responsabilité |
|---|---|
| `d4/server_app.py`, `d4/client_app.py` | Points d'entrée Flower et validation des messages clients |
| `d4/config/` | Paramètres typés, configuration effective et règles communes |
| `d4/federated/` | Orchestration serveur/client, stratégie et simulation de défaillance |
| `d4/learning/` | Contrat de backend, backend synthétique, modèle, données, entraînement et évaluation |
| `d4/monitoring/` | Mesures Flower, modèle commun de round, exports CSV/JSON |
| `d4/storage/` | Résolution des chemins et écritures atomiques des checkpoints |
| `run_experiments.py` | Campagnes paramétrées, manifeste et reprise des essais incomplets |
| `d4/data.py`, `d4/model.py`, `d4/train.py`, `d4/metrics.py`, etc. | Anciens chemins d'import conservés comme façades compatibles |
| `pyproject.toml`, `uv.lock` | Configuration et versions verrouillées, dont PyTorch CPU |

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
python -m pip install uv==0.13.10
uv sync --locked --extra dev
uv pip check
```

`uv.lock` est le verrou résolu utilisé par la CI. PyTorch provient de l'index
CPU officiel, et le verrou ne contient pas les dépendances CUDA.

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
python run_experiments.py --clients 2 --rounds 3
```

Le délai de processus est distinct du délai d'un round Flower :

```
python run_experiments.py --clients 2 --rounds 3 --process-timeout 3600
```

Chaque campagne crée un `manifest.json`. Pour reprendre les scénarios en échec
ou en attente sans relancer ceux déjà terminés :

```
python run_experiments.py --resume "C:\\Users\\<nom>\\d4-results\\campaign_<id>"
```

Un timeout du processus local n'arrête pas nécessairement le run déjà soumis au
SuperLink. Le manifeste enregistre alors `remote-state-uncertain=true` et le
runner suspend la campagne sans lancer le scénario suivant. Avant toute reprise,
il vérifie `flwr list local-deployment --format json` : la liste doit être
accessible et ne contenir aucun run actif. Si le SuperLink est inaccessible ou
qu'un run reste actif, la reprise est refusée. Le runner n'arrête jamais un run
automatiquement; vérifie son état avant de relancer la commande.

Le nombre demandé est contrôlé dans les exports de chaque round. Le `dropout-client`
désigne un `partition-id` Flower, et non l'identifiant réseau du SuperNode.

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

## Non implémenté dans ce prototype

- Intégration du dataset UCI HAR et de son partitionnement réel.
- Confidentialité différentielle avec Opacus et comptabilité epsilon/delta.
- Publication des métriques via MQTT et supervision Docker.
- Validation sur dix clients réels ou sur une infrastructure distribuée dédiée.

## État du projet

Prototype expérimental en cours de restructuration.

Le backend actuellement disponible utilise quatre caractéristiques et deux
classes synthétiques. Il ne charge pas UCI HAR et n'est pas destiné à une
utilisation clinique ou à un déploiement en production. Les octets exportés
mesurent les `ArrayRecord` logiques Flower et n'estiment pas tout le trafic
réseau.
