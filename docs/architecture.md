# Architecture cible D4

## Objectif

Cette modélisation décrit l’architecture cible du projet avant le prochain
refactoring. Elle sépare les responsabilités de configuration, d’apprentissage
fédéré, de machine learning, de monitoring, de stockage, de confidentialité,
d’intégration et d’expérimentation.

Les points d’entrée Flower `d4/server_app.py` et `d4/client_app.py` restent
inchangés afin de préserver la configuration actuelle de l’application.

## Diagrammes

Les sources PlantUML versionnables sont disponibles ici :

- [Diagramme de packages](diagrams/packages.puml)
- [Diagramme de composants](diagrams/components.puml)
- [Diagramme de classes](diagrams/classes.puml)
- [Diagramme de séquence](diagrams/sequence.puml)
- [Diagramme de déploiement](diagrams/deployment.puml)

## Organisation cible

```text
Federated-Learning/
├── d4/
│   ├── __init__.py
│   ├── server_app.py                 # Point d’entrée Flower conservé
│   ├── client_app.py                 # Point d’entrée Flower conservé
│   ├── config/
│   │   ├── __init__.py
│   │   ├── settings.py
│   │   └── validation.py
│   ├── federated/
│   │   ├── __init__.py
│   │   ├── server.py
│   │   ├── client.py
│   │   ├── strategy_factory.py
│   │   └── dropout.py
│   ├── learning/
│   │   ├── __init__.py
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── training.py
│   │   └── evaluation.py
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── communication.py
│   │   ├── metrics.py
│   │   └── exporter.py
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── checkpoint.py
│   │   └── paths.py
│   ├── privacy/
│   │   ├── __init__.py
│   │   ├── differential_privacy.py
│   │   └── accountant.py
│   ├── integration/
│   │   ├── __init__.py
│   │   └── mqtt_publisher.py
│   └── experiments/
│       ├── __init__.py
│       ├── scenarios.py
│       ├── runner.py
│       └── comparison.py
├── tests/
├── scripts/
│   └── check_model.py
├── docs/
│   ├── architecture.md
│   ├── integration.md
│   └── diagrams/
├── run_experiments.py
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

Cette arborescence est une cible de conception. R03 ne déplace pas encore les
fichiers Python existants et n’implémente pas les extensions futures.

## Responsabilités et découpage

| Package | Responsabilité | Modules actuels concernés |
| --- | --- | --- |
| `config` | Lire, normaliser et valider la configuration. | Configuration Flower dans `pyproject.toml` |
| `federated` | Orchestrer les rounds et construire les stratégies. | `server_app.py`, `client_app.py`, stratégies Flower |
| `learning` | Gérer données, modèle, entraînement et évaluation. | `data.py`, `model.py`, `train.py` |
| `monitoring` | Mesurer les communications et structurer les métriques. | `communication.py`, `metrics.py` |
| `storage` | Gérer les chemins et les checkpoints. | `checkpoint.py` |
| `privacy` | Ajouter ultérieurement clipping, bruit et comptabilité de confidentialité. | Extension Opacus future |
| `integration` | Publier les métriques vers l’infrastructure externe. | Extension MQTT future |
| `experiments` | Définir, lancer et comparer les scénarios. | `run_experiments.py` |
| `tests` | Protéger les comportements existants. | Suite ajoutée lors de R02 |

## Principes de conception

- Le code d’apprentissage ne dépend pas de MQTT.
- Le publisher MQTT ne connaît ni FedAvg ni FedProx.
- Les données d’entraînement restent locales aux clients.
- Les stratégies Flower restent responsables de l’agrégation.
- Le monitoring est ajouté par composition/mixin et ne change pas
  l’algorithme d’agrégation.
- Les exports locaux et la publication MQTT utilisent le même modèle de
  métriques.
- Les composants futurs Opacus et MQTT sont introduits derrière des contrats
  explicites et peuvent rester désactivés.

## Structures proposées

Les éléments suivants sont des contrats de conception, pas encore des classes
à implémenter dans R03 :

- `Settings` : configuration typée et validée.
- `RoundMetrics` : représentation commune d’un round pour CSV, JSON et MQTT.
- `LearningBackend` : interface permettant de remplacer le modèle ou les
  fonctions d’apprentissage sans modifier l’orchestration fédérée.
- `MetricsPublisher` : interface isolant MQTT du reste de l’application.

Les fonctions simples restent préférables pour la création des stratégies, la
sauvegarde des modèles et l’export local lorsqu’une classe n’apporte pas de
valeur supplémentaire.

## Design patterns retenus

| Pattern | Application |
| --- | --- |
| Strategy | FedAvg et FedProx fournis par Flower. |
| Factory | Création d’une stratégie ou d’un backend de modèle. |
| Adapter | Adaptation du backend de Mohammed au contrat D4. |
| Mixin | Monitoring commun aux stratégies Flower. |
| Observer / Callback | Collecte et publication après chaque round. |
| Dependency Injection | Remplacement indépendant des composants. |

Ces patterns sont des moyens de réduire le couplage, pas des obligations
d’implémenter davantage de classes.

