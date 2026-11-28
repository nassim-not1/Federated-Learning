"""Résolution commune des chemins de résultats et de checkpoints."""

from pathlib import Path


def resolve_user_path(path: str | Path) -> Path:
    """Résout les chemins relatifs depuis le dossier personnel utilisateur."""

    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else Path.home() / resolved
