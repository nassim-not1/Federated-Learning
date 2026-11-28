"""Contrat et sélection des backends d'apprentissage."""

from collections.abc import Mapping
from typing import Protocol

from torch import Tensor, nn
from torch.utils.data import DataLoader


class LearningBackend(Protocol):
    """Opérations d'apprentissage requises par l'orchestration fédérée."""

    name: str

    def create_model(self, seed: int) -> nn.Module: ...

    def load_data(
        self,
        partition_id: int,
        *,
        num_samples: int,
        non_iid: bool,
        batch_size: int,
        non_iid_ratio: float,
        seed: int,
    ) -> DataLoader: ...

    def load_state_dict(self, model: nn.Module, state: Mapping[str, Tensor]) -> None: ...


def get_backend(name: str = "synthetic") -> LearningBackend:
    """Retourne un backend connu et explicite."""

    if name != "synthetic":
        raise ValueError(
            f"Backend d'apprentissage inconnu : {name!r}. "
            "Seul 'synthetic' est actuellement disponible."
        )
    from d4.learning.synthetic import SyntheticBackend

    return SyntheticBackend()
