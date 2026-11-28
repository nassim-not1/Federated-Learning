# subprocess permet d'exécuter des commandes système
# depuis un programme Python.
import subprocess

# shutil permet notamment de localiser une commande
# installée dans notre environnement virtuel.
import shutil

# Modules pour lire le JSON et écrire le CSV.
import json
import csv

# Gestion portable des chemins.
from pathlib import Path

# Création d'un identifiant temporel pour chaque
# campagne d'expériences.
from datetime import datetime

# Génération d'un identifiant unique supplémentaire.
from uuid import uuid4

# Gestion des arguments transmis depuis le terminal.
import argparse

from d4.config import Settings, load_project_config


# ==================================================
# 1. CONFIGURATION GÉNÉRALE
# ==================================================

# Récupération du dossier racine du projet.
#
# __file__ représente le chemin de ce fichier Python.
# parent permet de récupérer son dossier.
PROJECT_DIR = Path(__file__).resolve().parent

# Nom du profil Flower configuré sur notre ordinateur.
SUPERLINK = "local-deployment"

# Dossier principal contenant les résultats.


# ==================================================
# 2. DÉFINITION DES EXPÉRIENCES
# ==================================================

# Chaque dictionnaire représente une expérience.
#
# Nous modifions uniquement les paramètres que
# nous souhaitons comparer :
# - stratégie ;
# - distribution des données ;
# - simulation des défaillances.
EXPERIMENTS = [

    {
        "name": "E01_fedavg_iid",
        "strategy": "fedavg",
        "non-iid": False,
        "simulate-dropout": False
    },

    {
        "name": "E02_fedavg_non_iid",
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": False
    },

    {
        "name": "E03_fedprox_iid",
        "strategy": "fedprox",
        "non-iid": False,
        "simulate-dropout": False
    },

    {
        "name": "E04_fedprox_non_iid",
        "strategy": "fedprox",
        "non-iid": True,
        "simulate-dropout": False
    },

    {
        "name": "E05_fedavg_dropout",
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": True
    },

    {
        "name": "E06_fedprox_dropout",
        "strategy": "fedprox",
        "non-iid": True,
        "simulate-dropout": True
    }
]


# ==================================================
# 3. PARAMÈTRES SPÉCIFIQUES AUX CAMPAGNES
# ==================================================

# Les valeurs par défaut restent dans pyproject.toml.
# Ces paramètres sont uniquement les contraintes
# volontaires du protocole expérimental.
CAMPAIGN_OVERRIDES = {
    # Utiliser tous les clients disponibles.
    "fraction-train": 1.0,

    # Utiliser uniquement l'évaluation centralisée.
    "fraction-evaluate": 0.0,
    "centralized-evaluation": True,

    # Le protocole expérimental actuel exige deux clients.
    "min-train-nodes": 2,
    "min-available-nodes": 2,

    # Garantir la disponibilité des résultats comparatifs.
    "communication-monitoring": True,
    "export-metrics": True,
    "save-global-model": True
}


# ==================================================
# 4. CONVERSION DE LA CONFIGURATION
# ==================================================

def build_run_config(config):

    # Liste contenant les paramètres qui seront
    # transmis à Flower avec --run-config.
    arguments = []

    # Parcours des clés et des valeurs du dictionnaire.
    for key, value in config.items():

        # Python représente les booléens par True/False.
        # Flower attend ici true/false.
        if isinstance(value, bool):
            value = str(value).lower()

        # Les chaînes de caractères doivent être
        # entourées de guillemets dans la configuration.
        elif isinstance(value, str):
            value = f"'{value}'"

        # Construction d'un argument.
        # Exemple : learning-rate=0.01
        arguments.append(f"{key}={value}")

    # Regroupement de tous les paramètres
    # dans une seule chaîne de caractères.
    return " ".join(arguments)


# ==================================================
# 5. LANCEMENT D'UNE EXPÉRIENCE
# ==================================================

def run_experiment(experiment, campaign_id, common_config):

    # Récupération du nom de l'expérience.
    name = experiment["name"]

    # Création d'une copie des paramètres communs.
    #
    # copy() évite de modifier le dictionnaire original.
    config = common_config.copy()

    # Ajout des paramètres spécifiques à l'expérience.
    config.update({
        "strategy": experiment["strategy"],
        "non-iid": experiment["non-iid"],
        "simulate-dropout": experiment["simulate-dropout"]
    })

    # Chaque expérience possède son propre dossier.
    #
    # Construire le dossier propre à cette expérience
    # à partir du dossier configuré par l'utilisateur.
    output_dir = (
        Path(common_config["results-dir"])
        / campaign_id
        / name
    )

    # Enregistrer le chemin dans la configuration Flower.
    config["results-dir"] = output_dir.as_posix()

    # Valider tous les paramètres avant de lancer Flower.
    Settings.from_config(config)

    # Convertir la configuration en arguments CLI.
    run_config = build_run_config(config)

    # Recherche de l'exécutable Flower.
    flwr_command = shutil.which("flwr")

    if flwr_command is None:
        raise RuntimeError(
            "Flower introuvable. Active ton environnement virtuel."
        )

    # Construction de la commande à exécuter.
    #
    # Chaque élément de cette liste représente
    # un argument de la commande.
    command = [
        flwr_command,
        "run",
        ".",
        SUPERLINK,
        "--stream",
        "--run-config",
        run_config
    ]

    print("\n" + "=" * 60)
    print(f"LANCEMENT : {name}")
    print("=" * 60)

    # Exécution de la commande Flower.
    #
    # subprocess.run attend la fin de la commande
    # avant de poursuivre le programme.
    #
    # cwd indique le dossier depuis lequel
    # la commande doit être exécutée.
    #
    # check=True déclenche une exception lorsque
    # la commande retourne un code d'erreur.
    subprocess.run(
        command,
        cwd=PROJECT_DIR,
        check=True
    )

    # Recherche du dossier de cette expérience.
    # Résoudre le chemin de l'expérience.
    experiment_dir = output_dir.expanduser()
    if not experiment_dir.is_absolute():
        experiment_dir = Path.home() / experiment_dir

    # Recherche du fichier JSON généré par metrics.py.
    json_files = list(
        experiment_dir.rglob("metrics.json")
    )

    # Vérification que l'expérience a effectivement
    # produit son fichier de résultats.
    #
    # Nous ne nous contentons pas du code de retour
    # de la commande Flower.
    if len(json_files) != 1:
        raise RuntimeError(
            f"Export JSON manquant ou ambigu : {name}"
        )

    # Lecture du résultat de cette expérience.
    with open(
        json_files[0],
        "r",
        encoding="utf-8"
    ) as file:

        result = json.load(file)

    # Vérification du nombre de rounds terminés.
    if (
        result["completed-rounds"]
        != config["num-server-rounds"]
    ):
        raise RuntimeError(
            f"Expérience incomplète : {name}"
        )

    # Vérification des contributions des clients.
    #
    # Nous attendons deux contributions par round,
    # sauf pendant la défaillance simulée.
    for row in result["rounds"]:

        # Le round 0 correspond à l'évaluation initiale.
        if row["round"] == 0:
            continue

        expected_clients = 2

        if (
            config["simulate-dropout"]
            and row["round"] == config["dropout-round"]
        ):
            expected_clients = 1

        if (
            row["selected-clients"] != 2
            or row["successful-clients"] != expected_clients
        ):
            raise RuntimeError(
                f"Participation inattendue : {name}, "
                f"round {row['round']}"
            )

    print(f"\nExpérience terminée : {name}")

    # Retour du résultat complet pour la comparaison.
    return result


# ==================================================
# 6. EXTRACTION DES MÉTRIQUES FINALES
# ==================================================

def extract_summary(experiment, result):

    # Récupération des métriques de tous les rounds.
    rows = result["rounds"]

    # Identification du dernier round.
    final_round = max(
        rows,
        key=lambda row: row["round"]
    )

    # Recherche des métriques initiales (round 0).
    initial_round = next(
        row for row in rows
        if row["round"] == 0
    )

    # Calcul de la durée cumulée des rounds.
    total_duration = sum(
        row["round-duration"]
        for row in rows
        if row["round-duration"] is not None
    )

    # Calcul du nombre total de contributions manquantes.
    total_failures = sum(
        row["failed-clients"]
        for row in rows
        if row["failed-clients"] is not None
    )

    # Création d'un dictionnaire contenant uniquement
    # les métriques utiles à notre comparaison.
    return {

        "experiment": experiment["name"],
        "run-id": result["run-id"],
        "strategy": experiment["strategy"],
        "non-iid": experiment["non-iid"],
        "simulate-dropout": experiment["simulate-dropout"],

        "completed-rounds": result["completed-rounds"],

        "initial-accuracy": initial_round["global-accuracy"],

        "final-accuracy": final_round["global-accuracy"],

        "final-loss": final_round["global-loss"],

        # Différence exprimée en points de pourcentage.
        "accuracy-gain-pp": round(
            (
                final_round["global-accuracy"]
                - initial_round["global-accuracy"]
            ) * 100,
            4
        ),

        "total-bytes": final_round["cumulative-bytes"],

        "total-duration": total_duration,

        "total-failures": total_failures,

        "checkpoint-path": result["checkpoint-path"]
    }


# ==================================================
# 7. SAUVEGARDE DU TABLEAU COMPARATIF
# ==================================================

def save_summary(summaries, campaign_dir):

    # Chemin du fichier récapitulatif.
    filepath = campaign_dir / "summary.csv"

    # Les clés du premier dictionnaire constituent
    # les noms des colonnes du fichier CSV.
    fields = list(summaries[0].keys())

    # Création du fichier CSV.
    with open(
        filepath,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        # Écriture des en-têtes.
        writer.writeheader()

        # Écriture d'une ligne pour chaque expérience.
        writer.writerows(summaries)

    print(f"\nRésumé sauvegardé : {filepath}")


# ==================================================
# 8. PROGRAMME PRINCIPAL
# ==================================================

def main():

    # Charger les paramètres de référence du projet.
    defaults = load_project_config(
        PROJECT_DIR / "pyproject.toml"
    )

    # Configuration des arguments du script.
    parser = argparse.ArgumentParser()

    # Permet de modifier le nombre de rounds
    # directement depuis le terminal.
    parser.add_argument(
        "--rounds",
        type=int,
        # Utiliser le nombre de rounds défini dans le TOML.
        default=defaults["num-server-rounds"]
    )

    # Permet de lancer seulement deux expériences
    # pour vérifier rapidement l'automatisation.
    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    # La campagne complète nécessite au moins
    # deux rounds pour tester la défaillance.
    if args.rounds < 2:
        parser.error("Utilise au moins deux rounds.")

    # Fusionner les valeurs par défaut et les contraintes
    # spécifiques aux campagnes expérimentales.
    common_config = {
        **defaults,
        **CAMPAIGN_OVERRIDES,
        # L'argument CLI est prioritaire.
        "num-server-rounds": args.rounds
    }

    # Création d'un identifiant unique pour la campagne.
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    campaign_id = (
        f"campaign_{timestamp}_{uuid4().hex[:8]}"
    )

    # Récupérer le dossier configuré dans pyproject.toml.
    results_root = Path(
        common_config["results-dir"]
    ).expanduser()

    # Les chemins relatifs sont résolus depuis
    # le dossier personnel de l'utilisateur.
    if not results_root.is_absolute():
        results_root = Path.home() / results_root

    # Création du dossier de la campagne.
    campaign_dir = results_root / campaign_id

    campaign_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # En mode rapide, nous comparons uniquement
    # FedAvg non-IID et FedProx non-IID.
    if args.quick:

        experiments = [
            EXPERIMENTS[1],
            EXPERIMENTS[3]
        ]

    else:
        experiments = EXPERIMENTS

    # Liste des résultats comparatifs.
    summaries = []

    print("Démarrage de la campagne expérimentale")
    print(f"Nombre d'expériences : {len(experiments)}")

    # Exécution successive des expériences.
    for experiment in experiments:

        # Lancer une expérience et lire son résultat.
        result = run_experiment(
            experiment,
            campaign_id,
            common_config
        )

        # Extraire les métriques finales.
        summary = extract_summary(
            experiment,
            result
        )

        # Ajouter le résultat à notre historique.
        summaries.append(summary)

        # Sauvegarder le résumé après chaque expérience.
        #
        # Ainsi, si une expérience suivante échoue,
        # les résultats précédents restent disponibles.
        save_summary(
            summaries,
            campaign_dir
        )

    print("\n" + "=" * 60)
    print("TOUTES LES EXPÉRIENCES SONT TERMINÉES")
    print(f"Résultats : {campaign_dir}")
    print("=" * 60)


# Exécuter main() uniquement lorsque ce fichier
# est lancé directement depuis le terminal.
if __name__ == "__main__":
    main()
