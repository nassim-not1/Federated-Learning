# Rapport de corrections D4

## Périmètre

Les corrections demandées dans le plan joint ont été rapprochées du code présent sur la branche `refactor/architecture`, après R06. La modification locale préexistante dans `d4/config/validation.py` — fusion des imports `TYPE_CHECKING` pour `Settings` et `ClientTrainSettings` — a été conservée.

Le projet n'avait pas de workflow CI, de backend R07, de manifeste de campagne ou d'écritures atomiques. La suite existante comptait 50 tests, tous réussis avant les changements.

## État des demandes

| Demande | État | Résultat |
|---|---|---|
| D02 — Intégration continue | Terminée | Workflow Python 3.11, CPU, `pip check`, Ruff et pytest sur push/PR vers `main` et `refactor/**`; permissions minimales de lecture. |
| D09 — Identifiant de partition | Terminée | Validation stricte du `partition-id`, records Flower requis et bornes vérifiées lorsqu'elles sont connues. Le `node_id` réseau reste distinct. |
| D10 / D19-bis — Validation commune | Terminée | Règles mutualisées, booléens refusés comme entiers, bornes de fractions, graines et décalages validés. Les alias tirets/underscores contradictoires échouent; les clés inconnues restent tolérées. Les constructeurs publics valident aussi. |
| D14 — Dépendances reproductibles | Terminée | `uv.lock` résolu depuis les index réels; l'entrée PyTorch pointe vers l'index CPU officiel et ne verrouille pas les dépendances CUDA. |
| D01 / D03 — Backend interchangeable | Terminée pour l'interface | `LearningBackend`, sélection `get_backend`, injection dans entraînement et évaluation, backend `synthetic` opérationnel. UCI HAR n'est pas implémenté. |
| D07 — Dataset vide | Terminée | Entraînement/évaluation lèvent une erreur explicite; le client renvoie une erreur Flower sans poids d'entraînement fictifs. |
| D15 — Test local | Terminée | Les valeurs historiques (100 observations, batch 32, graine 42) sont configurées et transmises dans `evaluate_config`. |
| D04 — Réponses et agrégations | Terminée | Sélection, réponses totales, erreurs, absences, modèles reçus, contributions acceptées et résultat d'agrégation sont distingués. Le callback ne double-compte pas. |
| D11 — Schéma commun | Terminée | `RoundMetrics` et package `d4/monitoring`; les 23 colonnes et leur ordre CSV sont préservés. Les octets sont explicitement des tailles logiques `ArrayRecord`. |
| D12 — JSON versionné | Terminée | Enveloppe locale version 1.0, lecteur rétrocompatible avec les exports sans version, rejet des clés dupliquées, constantes non standard et versions inconnues. Le futur payload MQTT est séparé. |
| D13 — Stockage | Terminée | Checkpoints, métriques et manifeste écrits atomiquement fichier par fichier; chemins relatifs depuis le dossier utilisateur; `weights_only=True`; métadonnées de backend/version et lecture des anciens checkpoints comme `synthetic`. |
| D08 — Statut serveur | Terminée | Exports progressifs, statuts `running/completed/failed/interrupted`, erreurs propagées et aucun checkpoint lorsque zéro agrégation a réussi. |
| D05 — Nombre de clients | Terminée | `--clients` (défaut 2), minima Flower cohérents, comptages contrôlés à chaque round et validation du partition-id ciblé par la défaillance. Le runner n'instancie pas les SuperNodes. |
| D06 — Timeout Flower | Terminée | Timeout du sous-processus indépendant de `round-timeout`, commande sans shell, configuration TOML sûre pour espaces/guillemets et traitement des erreurs de lancement, retour et délai dépassé. Un timeout local ne prouve pas l'annulation d'un run distant. |
| D08 — Reprise runner | Terminée | Manifeste versionné, statuts par scénario et tentative, dossiers distincts, reprise des scénarios en attente/en échec et conservation des succès. |
| D16 — Tests d'intégration | Terminée pour les intégrations en processus | Tests avec les véritables `ArrayRecord`, `MetricRecord`, `Message`, FedAvg et FedProx Flower, plus cas d'erreur, données vides, stockage et reprise. Aucun smoke test avec SuperLink/SuperNodes réels n'a été lancé. |
| D17 — Logging | Terminée | Journaux structurés pour les étapes serveur/client/runner; aucune donnée d'entraînement ou poids n'est journalisé. |
| D18 — README et UML | Terminée | Documentation et cinq diagrammes réalignés sur le runtime réel; HAR, confidentialité différentielle, MQTT et Docker sont indiqués comme futurs. |
| D19 — Formatage | Terminée | Ruff configuré; code et tests formatés et vérifiés. |

## Vérifications effectuées

- Avant changements : `python -m pytest -v` — **50 réussis**.
- Après changements : `python -m pytest -q` — **79 réussis**, deux avertissements de dépréciation Typer/Click.
- `ruff check d4 tests run_experiments.py` — réussi.
- `ruff format --check d4 tests run_experiments.py` — 53 fichiers déjà formatés.
- `python -m pip check` — aucune dépendance cassée.
- `uv lock` a régénéré `uv.lock` avec `torch==2.15.0` depuis l'index CPU explicite; le verrou sélectionne des roues CPU selon la plateforme et ne contient pas de dépendances CUDA.
- Les cinq sources PlantUML ont été actualisées; aucun moteur PlantUML n'était disponible pour les rendre dans cette session.

Le workflow CI a été ajouté mais n'a pas été exécuté sur GitHub dans cette session. Aucune campagne Flower distribuée ni expérience à dix clients n'a été lancée; elles nécessitent les SuperNodes et l'infrastructure configurés par l'utilisateur.

## Limites conservées

- Le backend disponible reste synthétique; aucun résultat ne représente UCI HAR ou des données médicales.
- Les octets mesurés excluent l'enveloppe réseau et ne sont pas une mesure physique du trafic.
- CSV et JSON sont chacun atomiques, sans transaction multi-fichier.
- La rétrocompatibilité checkpoint restaure les poids et métadonnées lisibles, sans promettre la reprise exacte de l'état d'entraînement ou du générateur aléatoire.
- L'état d'un run soumis au SuperLink doit être vérifié si le processus local est interrompu ou expire.

Aucun commit, push, déploiement ou run distant n'a été effectué.
