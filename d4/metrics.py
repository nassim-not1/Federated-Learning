# Module permettant de créer des fichiers CSV.
import csv

# Module permettant de créer des fichiers JSON.
import json

# Path permet de manipuler les fichiers et les dossiers
# indépendamment du système d'exploitation.
from pathlib import Path

# Permet d'enregistrer la date de l'expérience.
from datetime import datetime, timezone


# ==================================================
# 1. DÉFINITION DES COLONNES DU FICHIER CSV
# ==================================================

# Cette liste définit les métriques que nous souhaitons
# retrouver dans notre fichier CSV.
#
# Chaque ligne représentera un round d'apprentissage.
CSV_FIELDS = [

    # Identification de l'expérience.
    "run-id",
    "strategy",
    "non-iid",
    "round",

    # Performances des modèles locaux.
    "train-accuracy",
    "train-loss",

    # Évaluation fédérée réalisée par les clients.
    "eval-accuracy",
    "eval-loss",

    # Évaluation centralisée du modèle global.
    "global-accuracy",
    "global-loss",
    "global-num-examples",

    # Communications pendant l'entraînement.
    "train-download-bytes",
    "train-upload-bytes",

    # Communications pendant l'évaluation fédérée.
    "eval-download-bytes",
    "eval-upload-bytes",

    # Coût total des communications.
    "download-bytes",
    "upload-bytes",
    "total-bytes",
    "cumulative-bytes",

    # Durée du round.
    "round-duration",

    # Participation des clients.
    "selected-clients",
    "successful-clients",
    "failed-clients"
]


# ==================================================
# 2. COLLECTE DES MÉTRIQUES
# ==================================================

def collect_metrics(
    result,
    config,
    run_id,
    communication_history,
    completed_rounds
):

    # result est l'objet retourné par strategy.start().
    #
    # Il contient les historiques des métriques
    # enregistrées automatiquement par Flower.

    # Métriques d'entraînement des clients.
    train_history = result.train_metrics_clientapp

    # Métriques d'évaluation fédérée.
    eval_history = result.evaluate_metrics_clientapp

    # Métriques d'évaluation centralisée.
    global_history = result.evaluate_metrics_serverapp

    # Transformation de l'historique des communications
    # en dictionnaire indexé par numéro de round.
    #
    # Exemple :
    # {
    #     1: {...},
    #     2: {...},
    #     3: {...}
    # }
    communication_by_round = {
        row["round"]: row
        for row in communication_history
    }

    # Récupération de tous les rounds présents
    # dans les différents historiques.
    #
    # set() évite les doublons.
    # L'opérateur | réalise l'union des ensembles.
    #
    # Le round 0 sera inclus si l'évaluation
    # centralisée initiale a été effectuée.
    rounds = sorted(
        set(completed_rounds)
        | set(train_history)
        | set(eval_history)
        | set(global_history)
        | set(communication_by_round)
    )

    # Liste contenant les futures lignes du CSV
    # et les métriques du fichier JSON.
    rows = []

    # Parcours de tous les rounds dans l'ordre.
    for server_round in rounds:

        # Initialisation de toutes les métriques à None.
        #
        # None signifie que la métrique n'est pas disponible.
        # On ne met pas 0, car zéro serait une mesure réelle.
        row = {
            field: None
            for field in CSV_FIELDS
        }

        # Informations générales de cette ligne.
        #
        # L'identifiant Flower est converti en texte
        # pour conserver sa valeur exacte dans le JSON.
        row["run-id"] = str(run_id)
        row["strategy"] = config["strategy"]
        row["non-iid"] = config["non-iid"]
        row["round"] = server_round


        # ------------------------------------------
        # A. MÉTRIQUES D'ENTRAÎNEMENT
        # ------------------------------------------

        # get() retourne un dictionnaire vide
        # si aucune métrique n'existe pour ce round.
        train_metrics = train_history.get(
            server_round, {}
        )

        row["train-accuracy"] = train_metrics.get(
            "train-accuracy"
        )

        row["train-loss"] = train_metrics.get(
            "train-loss"
        )


        # ------------------------------------------
        # B. ÉVALUATION FÉDÉRÉE
        # ------------------------------------------

        eval_metrics = eval_history.get(
            server_round, {}
        )

        row["eval-accuracy"] = eval_metrics.get(
            "eval-accuracy"
        )

        row["eval-loss"] = eval_metrics.get(
            "eval-loss"
        )


        # ------------------------------------------
        # C. ÉVALUATION CENTRALISÉE
        # ------------------------------------------

        global_metrics = global_history.get(
            server_round, {}
        )

        row["global-accuracy"] = global_metrics.get(
            "global-accuracy"
        )

        row["global-loss"] = global_metrics.get(
            "global-loss"
        )

        row["global-num-examples"] = global_metrics.get(
            "num-examples"
        )


        # ------------------------------------------
        # D. COMMUNICATIONS ET PARTICIPATION
        # ------------------------------------------

        # Récupération des mesures calculées
        # dans notre fichier communication.py.
        network_metrics = communication_by_round.get(
            server_round, {}
        )

        # Liste des métriques réseau à récupérer.
        network_fields = [
            "train-download-bytes",
            "train-upload-bytes",
            "eval-download-bytes",
            "eval-upload-bytes",
            "download-bytes",
            "upload-bytes",
            "total-bytes",
            "cumulative-bytes",
            "round-duration",
            "selected-clients",
            "successful-clients",
            "failed-clients"
        ]

        # Copie des mesures dans la ligne actuelle.
        for field in network_fields:
            row[field] = network_metrics.get(field)

        # Ajout de la ligne à l'historique complet.
        rows.append(row)

    return rows


# ==================================================
# 3. EXPORT DES RÉSULTATS
# ==================================================

def export_metrics(
    result,
    config,
    run_id,
    communication_history,
    completed_rounds,
    checkpoint_path=None
):

    # ------------------------------------------
    # A. PRÉPARATION DU DOSSIER
    # ------------------------------------------

    # Lecture du dossier défini dans pyproject.toml.
    directory = Path(config["results-dir"]).expanduser()

    # Comme pour les checkpoints, nous utilisons
    # le dossier personnel si le chemin est relatif.
    #
    # Cela évite les problèmes liés au répertoire
    # d'exécution utilisé par Flower.
    if not directory.is_absolute():
        directory = Path.home() / directory

    # Création d'un sous-dossier propre à l'expérience.
    #
    # Chaque run_id est unique.
    # Nous évitons ainsi d'écraser les résultats précédents.
    run_directory = directory / (
        f"{config['strategy']}_{run_id}"
    )

    run_directory.mkdir(
        parents=True,
        exist_ok=True
    )


    # ------------------------------------------
    # B. COLLECTE DES RÉSULTATS
    # ------------------------------------------

    rows = collect_metrics(
        result=result,
        config=config,
        run_id=run_id,
        communication_history=communication_history,
        completed_rounds=completed_rounds
    )


    # ------------------------------------------
    # C. EXPORT AU FORMAT CSV
    # ------------------------------------------

    csv_path = run_directory / "metrics.csv"

    # "w" signifie ouverture en mode écriture.
    #
    # newline="" évite les lignes vides supplémentaires
    # dans les fichiers CSV sous Windows.
    #
    # utf-8-sig facilite notamment la lecture
    # des caractères accentués dans Excel.
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        # DictWriter convertit chaque dictionnaire
        # Python en une ligne du fichier CSV.
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        # Écriture des noms des colonnes.
        writer.writeheader()

        # Écriture de toutes les métriques.
        writer.writerows(rows)


    # ------------------------------------------
    # D. EXPORT AU FORMAT JSON
    # ------------------------------------------

    json_path = run_directory / "metrics.json"

    # Construction d'un document contenant
    # toutes les informations de l'expérience.
    payload = {

        # Identifiant unique Flower.
        "run-id": str(run_id),

        # Date et heure de l'export en UTC.
        "exported-at": datetime.now(
            timezone.utc
        ).isoformat(),

        # Configuration complète de l'expérience.
        "config": dict(config),

        # Nombre de rounds réellement terminés.
        "completed-rounds": len(completed_rounds),

        # Type de mesure des communications.
        "communication-measurement":
            "Logical Flower ArrayRecord bytes",

        # Chemin du modèle sauvegardé, s'il existe.
        "checkpoint-path": (
            str(checkpoint_path)
            if checkpoint_path is not None
            else None
        ),

        # Métriques de tous les rounds.
        "rounds": rows
    }

    # Écriture du document JSON.
    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        # indent=4 rend le fichier facilement lisible.
        #
        # ensure_ascii=False conserve les accents.
        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False
        )


    # ------------------------------------------
    # E. RETOUR DES CHEMINS
    # ------------------------------------------

    # Le serveur utilisera ces chemins
    # pour afficher l'emplacement des fichiers.
    return csv_path, json_path