"""Compatibilité d'import avec le stockage historique ``d4.checkpoint``."""

from d4.storage.checkpoint import load_global_model, save_global_model

__all__ = ["load_global_model", "save_global_model"]
