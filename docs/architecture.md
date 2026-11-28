# Architecture D4

## État implémenté

Les points d'entrée configurés par Flower restent `d4/server_app.py` et
`d4/client_app.py`. Ils délèguent l'orchestration à `d4/federated/` et
consomment la configuration centralisée dans `d4/config/`.

```text
d4/
├── server_app.py, client_app.py       # Entrées Flower et validation des messages
├── config/                            # Settings, ClientTrainSettings, validation
├── federated/                         # Orchestration et stratégie Flower
├── learning/
│   ├── backend.py                     # LearningBackend, get_backend
│   ├── synthetic.py                   # Unique backend livré aujourd'hui
│   ├── data.py, model.py              # Données et modèle synthétiques
│   ├── training.py, evaluation.py     # Entraînement et évaluations
├── monitoring/
│   ├── communication.py               # Mixin des stratégies Flower natives
│   ├── metrics.py                     # RoundMetrics et schéma CSV/JSON
│   └── exporter.py                    # Écriture des exports
└── storage/
    ├── checkpoint.py                  # Checkpoints versionnés et rétrocompatibles
    ├── paths.py                       # Chemins relatifs depuis le dossier utilisateur
    └── atomic.py                      # Écriture temporaire puis remplacement

run_experiments.py                     # Campagnes et manifeste de reprise
```

Les modules historiques `d4.data`, `d4.model`, `d4.train`, `d4.metrics`,
`d4.communication` et `d4.checkpoint` restent de petites façades d'import.
Leur présence permet aux anciens scripts et aux tests existants de continuer à
utiliser les noms R02–R06.

## Backend d'apprentissage

`LearningBackend` définit les opérations requises par l'orchestration : créer
un modèle, fournir un `DataLoader` pour un identifiant de partition et charger
les poids Flower dans un modèle. L'entraînement et l'évaluation génériques
restent dans `d4.learning.training`.

`get_backend("synthetic")` est le seul choix actuellement disponible. Il
reprend le MLP historique à quatre entrées et deux classes et les données
générées localement. Un backend HAR n'est pas simulé ni annoncé comme
implémenté. Le contrat permet d'injecter un autre backend sans changer
l'orchestration, mais ses dimensions et son protocole restent à convenir avec
l'équipe qui fournira les données réelles.

Le client valide `partition-id` comme entier strict (les booléens sont refusés),
positif ou nul. Le nombre total de partitions peut être vérifié lorsqu'il est
connu. Ce partition-id est distinct de `node_id` réseau Flower. La configuration
des SuperNodes doit attribuer des partitions uniques ; l'application ne peut
pas prouver leur unicité entre processus distants.

## Contrats de configuration

`Settings.from_config` accepte les clés TOML à tirets et leurs alias Python à
underscores si une seule forme est fournie ou si les deux valeurs sont
identiques. Des valeurs contradictoires échouent. Les clés inconnues sont
ignorées pour permettre à Flower d'ajouter des valeurs sans casser D4 ; chaque
paramètre consommé est typé et validé avant utilisation.

Les fractions sont validées avec leurs bornes propres :
`fraction-train ∈ ]0, 1]`, `fraction-evaluate ∈ [0, 1]`. Les booléens ne sont
pas acceptés comme entiers. Les valeurs numériques doivent être finies, les
minima Flower cohérents, les graines compatibles avec PyTorch et les décalages
de graine vérifiés au point où l'identifiant de partition est connu.

Les paramètres d'évaluation locale historiques (100 observations, batch 32,
graine 42) figurent dans la configuration et sont transmis dans le message
d'évaluation Flower. Un message historique sans ce record garde ces mêmes
valeurs de repli.

## Mesures Flower

`MonitoredFedAvg` et `MonitoredFedProx` héritent des stratégies natives.
Le mixin compte séparément les clients sélectionnés, les réponses totales,
les réponses d'erreur, les réponses manquantes, les réponses contenant des
poids, les contributions retenues après agrégation et l'état d'agrégation.
Une réponse avec des poids n'est pas considérée comme une contribution réussie
si Flower n'a pas produit d'ArrayRecord agrégé.

Le CSV garde ses 23 colonnes historiques et leur ordre. `successful-clients`
correspond aux contributions acceptées par une agrégation réussie ;
`failed-clients` correspond aux clients sélectionnés sans contribution
acceptée. Les diagnostics plus détaillés sont conservés dans l'enveloppe JSON.

Les mesures en octets utilisent `ArrayRecord.count_bytes()`. Elles décrivent la
taille logique des poids Flower et excluent les en-têtes, métadonnées, reprises,
chiffrement et transport. `eval-upload-bytes = 0` signifie qu'aucun
ArrayRecord de poids n'a été retourné pour l'évaluation ; les métriques et le
protocole peuvent toujours générer du trafic.

## Statuts, exports et stockage

Les exports JSON portent `schema-version = "1.0"`, un statut (`running`,
`completed`, `failed` ou `interrupted`), les identifiants de rounds agrégés et
les rounds tentés. Les nombres non finis deviennent `null`. Le lecteur accepte
les anciens exports sans version, rejette les clés dupliquées, les constantes
JSON non standard et les versions inconnues. Cet export local ne constitue pas
le schéma proposé pour MQTT.

Le serveur écrit une progression après chaque callback de round et relaie les
exceptions Flower. Il ne crée pas de checkpoint lorsqu'aucune agrégation n'a
réussi. Chaque fichier est remplacé atomiquement depuis un temporaire du même
dossier ; CSV et JSON forment deux fichiers distincts et ne sont pas une
transaction groupée.

Le format de checkpoint courant est la version 1 et inclut le backend ainsi
que la configuration. Le chargement conserve `torch.load(weights_only=True)`.
Un checkpoint historique sans version est lu comme backend `synthetic`, ce qui
ne promet pas une reprise exacte de l'état d'entraînement ou du RNG.

Les chemins relatifs de résultats et de checkpoints restent résolus depuis le
dossier personnel. Les manifests de campagne sont également versionnés et
écrits atomiquement. Les nouvelles tentatives utilisent des dossiers séparés ;
les scénarios terminés sont conservés lors d'une reprise.

## Extensions non implémentées

Il n'existe pas encore de backend UCI HAR, de confidentialité différentielle,
de publisher MQTT, de broker ou de chaîne Node-RED/InfluxDB/Grafana. Les
diagrammes les indiquent comme propositions futures plutôt que comme composants
du runtime actuel.

## Diagrammes

- [Packages](diagrams/packages.puml)
- [Composants](diagrams/components.puml)
- [Classes et contrats](diagrams/classes.puml)
- [Séquence](diagrams/sequence.puml)
- [Déploiement](diagrams/deployment.puml)
