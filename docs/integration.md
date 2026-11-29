# Contrats d'intégration D4

Ce document distingue les contrats effectivement utilisés par le prototype des
interfaces externes encore à réaliser.

## Backend d'apprentissage disponible

Le protocole `d4.learning.backend.LearningBackend` est la frontière entre
l'orchestration Flower et le modèle/dataset. Il expose :

| Opération | Résultat |
|---|---|
| `create_model(seed)` | Modèle PyTorch compatible avec le backend. |
| `load_data(partition_id, ...)` | `DataLoader` local à une partition ou au dataset de test. |
| `load_state_dict(model, state)` | Charge les poids d'un `ArrayRecord` dans le modèle. |

Les fonctions génériques `d4.learning.training.train` et `evaluate` prennent le
modèle et le `DataLoader`. Un DataLoader vide déclenche une erreur explicite ;
le client renvoie alors un message d'erreur Flower au lieu d'envoyer des poids
non entraînés ou des métriques indéfinies.

Le seul backend livré est `synthetic`, configurable par `learning-backend`.
Il crée un MLP à quatre entrées et deux sorties et des données de démonstration
générées localement. UCI HAR et ses transformations ne sont pas encore
branchés. Les clients et le serveur doivent employer le même backend et des
architectures de poids compatibles.

## Messages du client Flower

Un message d'entraînement contient `arrays` (modèle global) et `config`
(paramètres locaux et numéro de round). Un message d'évaluation contient
`arrays` et, dans la version actuelle, `config` avec les paramètres
d'évaluation locale. Les messages plus anciens sans `config` d'évaluation
utilisent le profil historique : 100 observations, batch de 32, graine 42.

Les records manquants, les types incompatibles et les `partition-id` non
entiers, négatifs ou hors plage connue sont rejetés. `partition-id` sert au
partitionnement des données ; il ne représente pas le `node_id` réseau Flower.
La configuration de déploiement doit garantir des partition-id uniques. D4
ne dispose pas d'une vue globale des configurations des SuperNodes pour
détecter un doublon distant.

Une erreur de client retourne un `Message` Flower d'erreur. Le motif de
défaillance simulée inclut la partition et le round pour permettre au runner
de vérifier le scénario. Les exceptions locales complètes restent dans le
journal du client, pas dans les paramètres du modèle.

## Mesures et exports réellement produits

`d4.monitoring.RoundMetrics` représente les lignes CSV. `metrics.csv` conserve
les 23 colonnes historiques dans le même ordre. `metrics.json` utilise une
enveloppe indépendante avec `schema-version: "1.0"`, statut du run et
diagnostics Flower.

`selected-clients` compte les messages d'entraînement configurés par Flower.
`model-reply-clients` compte les réponses sans erreur contenant un ArrayRecord.
`accepted-contributions` et `successful-clients` comptent les poids inclus
dans une agrégation Flower réussie. `error-replies`, `missing-replies` et
`aggregation-succeeded` distinguent les autres cas. `failed-clients` est le
nombre sélectionné moins le nombre de contributions acceptées.

Les octets rapportés sont la taille logique des `ArrayRecord` avec
`count_bytes()`. Ils ne mesurent pas le trafic physique complet. Une valeur
`eval-upload-bytes = 0` signifie qu'aucun poids ArrayRecord n'a été renvoyé ;
elle ne signifie pas que l'évaluation n'a généré aucun trafic Flower.

Les CSV et JSON sont remplacés atomiquement, fichier par fichier. Les deux
exports ne forment pas une transaction groupée. Les non-finis sont représentés
par `null`. Le lecteur accepte les exports JSON historiques non versionnés et
rejette une version inconnue, des clés dupliquées ou `NaN`/`Infinity` non
standard. Le format local est distinct du payload MQTT ci-dessous.

Le serveur exporte d'abord `running`, puis `completed` seulement après le retour
de Flower, le chargement des poids et les sauvegardes activées. Une erreur de
finalisation déclenche une tentative d'export `failed`; une interruption
déclenche `interrupted`. Les métriques des rounds déjà agrégés sont conservées.
`checkpoint-path` reste `null` tant qu'aucune sauvegarde n'a réussi; si un
checkpoint a été écrit avant une erreur d'export, sa référence est conservée.
Une erreur secondaire lors de l'export de diagnostic est journalisée sans
masquer l'exception initiale. Si le stockage est inaccessible, l'écriture du
statut terminal ne peut pas être garantie. Avec `export-metrics=false`, aucun
fichier de métriques n'est créé; avec `save-global-model=false`, aucun
checkpoint n'est créé.

## Manifeste et reprise de campagnes

`run_experiments.py` écrit un `manifest.json` versionné. Chaque scénario garde
son statut, ses tentatives et son résumé. Une nouvelle tentative reçoit un
dossier indépendant ; les scénarios terminés ne sont pas relancés par
`--resume`. Un timeout local après l'appel à Flower marque
`remote-state-uncertain=true`; aucun scénario suivant n'est soumis. Cette
incertitude est aussi vérifiée pour les anciennes tentatives locales marquées
`running` ou `interrupted`. La reprise appelle
`flwr list local-deployment --format json` et n'est permise que si le SuperLink répond et si aucun run n'est
actif. En cas de connexion impossible, de réponse illisible ou de run actif, la
campagne reste suspendue. Aucun run n'est arrêté automatiquement, car le runner
ne possède pas avec certitude son identifiant après une perte de processus.
Après vérification, une nouvelle tentative utilise un dossier séparé et
conserve l'historique et les résultats des précédentes tentatives.

Le nombre de clients demandé est vérifié dans chaque round après l'export :
nombre sélectionné, nombre de réponses et nombre de contributions agrégées.
Le test de défaillance n'est attendu qu'au round configuré et seulement si la
réponse porte le `partition-id` et le round visés.

## Interface MQTT proposée, non implémentée

Les champs ci-dessous sont une proposition pour l'équipe d'intégration. Aucun
publisher, broker ni envoi réseau n'est créé par le prototype actuel.

| Champ proposé | Sens |
|---|---|
| `schema-version` | Version propre au futur payload MQTT. |
| `run-id`, `strategy`, `round` | Identité du run et du round. |
| `global-accuracy`, `global-loss` | Résultat centralisé ou `null`. |
| `total-bytes`, `cumulative-bytes`, `round-duration` | Mesures logiques D4 ; les octets ne sont pas le trafic physique. |
| `selected-clients`, `successful-clients`, `failed-clients` | Participation selon les définitions ci-dessus. |
| `privacy-enabled`, `epsilon`, `delta` | Champs futurs ; confidentialité différentielle non disponible. |

Avant de publier, l'équipe devra fixer le topic, QoS, politique de reconnexion,
authentification, rétention, version du schéma et sémantique de confidentialité.
Le publisher ne devra pas modifier les poids ni choisir FedAvg/FedProx.

## Responsabilités externes à confirmer

- Dataset réel : dimensions, classes, prétraitement et propriété des partitions.
- Flower : nombre de SuperNodes, disponibilité, mapping partition-id/node-id et
  timeout du run.
- IoT : topic MQTT, authentification et schéma de supervision.
- Confidentialité : mécanisme et comptabilité par client et par run.
- Infrastructure : configuration réseau, persistance et supervision Docker.
