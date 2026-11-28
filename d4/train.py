"""Compatibilité d'import avec les fonctions historiques ``d4.train``."""

from d4.learning.training import evaluate, train

__all__ = ["evaluate", "train"]
