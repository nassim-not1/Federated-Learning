"""Backend synthétique par défaut, conservé pour compatibilité D4 v1."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from d4.learning.data import load_data
from d4.learning.model import Net


class SyntheticBackend:
    """Implémente le contrat LearningBackend avec Net et données synthétiques."""

    name = "synthetic"

    def create_model(self, seed: int) -> nn.Module:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return Net()

    def load_data(
        self,
        partition_id: int,
        *,
        num_samples: int,
        non_iid: bool,
        batch_size: int,
        non_iid_ratio: float,
        seed: int,
    ) -> DataLoader:
        return load_data(
            client_id=partition_id,
            num_samples=num_samples,
            non_iid=non_iid,
            batch_size=batch_size,
            non_iid_ratio=non_iid_ratio,
            seed=seed,
        )

    def load_state_dict(self, model: nn.Module, state: Mapping[str, Tensor]) -> None:
        model.load_state_dict(state)
