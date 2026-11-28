# PyTorch permet de sauvegarder et de charger
# les paramètres des réseaux de neurones.
import torch

# Path permet de manipuler les chemins et les dossiers.
from pathlib import Path


# ==================================================
# 1. SAUVEGARDE DU MODÈLE GLOBAL
# ==================================================

def save_global_model(model, config, run_id):

    # Récupération du dossier de sauvegarde
    # défini dans pyproject.toml.
    directory = Path(config["checkpoint-dir"]).expanduser()

    # Si le chemin est relatif, on utilise le dossier
    # personnel de l'utilisateur comme point de départ.
    #
    # Cela évite de sauvegarder dans un dossier temporaire
    # utilisé par Flower pendant son exécution.
    if not directory.is_absolute():
        directory = Path.home() / directory

    # Création automatique du dossier s'il n'existe pas.
    #
    # parents=True : crée également les dossiers parents.
    # exist_ok=True : aucune erreur si le dossier existe.
    directory.mkdir(parents=True, exist_ok=True)

    # Récupération du nom de l'algorithme utilisé.
    strategy = config["strategy"]

    # Construction d'un nom unique pour chaque expérience.
    #
    # run_id est l'identifiant de l'expérience Flower.
    # Il permet d'éviter d'écraser les anciens modèles.
    filename = f"global_{strategy}_{run_id}.pth"

    # Construction du chemin complet du fichier.
    filepath = directory / filename

    # Préparation des informations à sauvegarder.
    checkpoint = {

        # Paramètres entraînés du modèle :
        # poids et biais de toutes les couches.
        "model_state_dict": model.state_dict(),

        # Configuration complète de l'expérience.
        # Elle permet de retrouver les hyperparamètres
        # utilisés pour entraîner ce modèle.
        "config": dict(config),

        # Identifiant unique de l'expérience Flower.
        "run_id": run_id
    }

    # Écriture des informations dans le fichier .pth.
    torch.save(checkpoint, filepath)

    # Retour du chemin pour pouvoir l'afficher.
    return filepath


# ==================================================
# 2. CHARGEMENT DU MODÈLE GLOBAL
# ==================================================

def load_global_model(model, filepath):

    # Lecture du fichier sauvegardé.
    #
    # map_location="cpu" permet de charger le modèle
    # sur un ordinateur sans GPU.
    #
    # weights_only=True limite les types d'objets
    # pouvant être désérialisés par PyTorch.
    checkpoint = torch.load(
        filepath,
        map_location="cpu",
        weights_only=True
    )

    # Restauration des poids et des biais entraînés.
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Activation du mode évaluation.
    # Le modèle est maintenant prêt pour les prédictions.
    model.eval()

    # Retour du modèle et des informations de l'expérience.
    return model, checkpoint