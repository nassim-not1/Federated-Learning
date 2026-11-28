"""Lecture et écriture des checkpoints D4."""

from pathlib import Path

import torch

from d4.storage.atomic import atomic_write
from d4.storage.paths import resolve_user_path


CHECKPOINT_FORMAT_VERSION = 1


def save_global_model(model, config, run_id, backend: str | None = None) -> Path:
    """Sauvegarde les poids et métadonnées sans exposer de fichier partiel."""

    directory = resolve_user_path(config["checkpoint-dir"])
    directory.mkdir(parents=True, exist_ok=True)
    strategy = config["strategy"]
    filepath = directory / f"global_{strategy}_{run_id}.pth"
    backend_name = backend or config.get("learning-backend", "synthetic")
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "config": dict(config),
        "run_id": run_id,
        "backend": backend_name,
    }
    atomic_write(filepath, lambda stream: torch.save(checkpoint, stream))
    return filepath


def load_global_model(model, filepath):
    """Charge un checkpoint versionné ou historique de manière restreinte."""

    checkpoint = torch.load(
        filepath,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint invalide : le contenu doit être un objet.")
    version = checkpoint.get("format_version", 0)
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version > CHECKPOINT_FORMAT_VERSION
    ):
        raise ValueError(f"Version de checkpoint non prise en charge : {version!r}.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint invalide : model_state_dict est absent.")
    checkpoint.setdefault("backend", "synthetic")
    checkpoint.setdefault("format_version", 0)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
