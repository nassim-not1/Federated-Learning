# Contrats d’intégration D4

Ce document fixe les informations attendues entre les composants avant les
travaux d’intégration de Mohammed et d’Ayoub. Les valeurs du payload ci-dessous
sont illustratives ; le contrat et sa version sont les éléments stables.

## Contrat avec le backend de machine learning

Le backend d’apprentissage doit pouvoir être utilisé depuis un client fédéré
sans exposer de dépendance au monitoring ou à MQTT.

| Opération | Résultat attendu |
| --- | --- |
| `create_model()` | Modèle PyTorch compatible avec tous les clients. |
| `load_train_data(client_id, config)` | `DataLoader` correspondant à la partition locale du client. |
| `load_test_data(config)` | `DataLoader` d’évaluation reproductible. |
| `train(model, train_loader, config)` | Modèle local entraîné et métriques d’entraînement associées. |
| `evaluate(model, test_loader)` | Couple `loss`, `accuracy`. |

Points à valider avec Mohammed :

- dimensions des entrées et des sorties ;
- nombre et codage des classes ;
- type et forme des partitions locales ;
- signatures définitives des fonctions ;
- hyperparamètres transmis par la configuration ;
- compatibilité CPU/GPU et reproductibilité.

Le contrat conceptuel correspondant est `LearningBackend`, décrit dans le
[diagramme de classes](diagrams/classes.puml).

## Contrat avec l’infrastructure IoT

### Transport

- Topic MQTT proposé : `d4/federated/metrics`
- Format : JSON UTF-8
- Version du schéma : `schema-version = "1.0"`
- Publication : une mesure après chaque round terminé
- Producteur : `MetricsPublisher` côté serveur

### Payload

```json
{
    "schema-version": "1.0",
    "run-id": "123456",
    "strategy": "fedprox",
    "round": 3,
    "global-accuracy": 0.871,
    "global-loss": 0.51151,
    "total-bytes": 4000,
    "cumulative-bytes": 12000,
    "round-duration": 23.5,
    "selected-clients": 10,
    "successful-clients": 9,
    "failed-clients": 1,
    "privacy-enabled": false,
    "epsilon": null,
    "delta": null
}
```

### Champs

| Champ | Type | Signification |
| --- | --- | --- |
| `schema-version` | chaîne | Version du contrat de message. |
| `run-id` | chaîne | Identifiant de l’expérience. |
| `strategy` | chaîne | Stratégie fédérée utilisée, par exemple `fedavg` ou `fedprox`. |
| `round` | entier | Numéro du round fédéré. |
| `global-accuracy` | nombre ou `null` | Accuracy du modèle global. |
| `global-loss` | nombre ou `null` | Loss du modèle global. |
| `total-bytes` | entier ou `null` | Volume de communication du round. |
| `cumulative-bytes` | entier ou `null` | Volume cumulé depuis le début du run. |
| `round-duration` | nombre ou `null` | Durée du round en secondes. |
| `selected-clients` | entier ou `null` | Clients sélectionnés pour le round. |
| `successful-clients` | entier ou `null` | Clients ayant fourni une contribution exploitable. |
| `failed-clients` | entier ou `null` | Clients sélectionnés sans contribution exploitable. |
| `privacy-enabled` | booléen | Indique si la confidentialité différentielle est active. |
| `epsilon` | nombre ou `null` | Budget epsilon lorsqu’il est disponible. |
| `delta` | nombre ou `null` | Budget delta lorsqu’il est disponible. |

Quand la confidentialité différentielle est désactivée, `privacy-enabled` vaut
`false` et `epsilon`/`delta` valent `null`. Leur portée exacte devra être
précisée avec l’intégration Opacus, notamment par client et pour l’ensemble du
run.

## Compatibilité des exports

Le même modèle `RoundMetrics` doit pouvoir alimenter :

1. `metrics.csv` ;
2. `metrics.json` ;
3. le payload MQTT ;
4. `summary.csv` après comparaison des expériences.

Les noms de champs doivent rester stables ou être accompagnés d’une nouvelle
version de schéma.

## Séparation des responsabilités

- Flower transporte les paramètres et les résultats nécessaires à
  l’apprentissage fédéré.
- MQTT transporte les métriques destinées à la supervision.
- Mosquitto assure le broker ; Node-RED, InfluxDB et Grafana appartiennent à
  la chaîne de supervision.
- Aucun composant MQTT ne doit modifier les paramètres du modèle ni décider de
  l’algorithme d’agrégation.

