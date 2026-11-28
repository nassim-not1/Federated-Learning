"""Générateur déterministe des données synthétiques D4."""

import math

import torch
from torch.utils.data import DataLoader, TensorDataset


def load_data(
    client_id: int,
    num_samples: int = 200,
    non_iid: bool = False,
    batch_size: int = 32,
    non_iid_ratio: float = 0.9,
    seed: int = 42,
) -> DataLoader:
    """Construit une partition locale reproductible pour un client."""

    for name, value in (("client_id", client_id), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} doit être un entier.")
    if client_id < 0:
        raise ValueError("client_id doit être positif ou nul.")
    if not -(2**63) <= seed + client_id <= 2**64 - 1:
        raise ValueError("seed + client_id est hors plage pour PyTorch.")
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("num_samples doit être un entier strictement positif.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size doit être un entier strictement positif.")
    if isinstance(non_iid, bool) is False:
        raise ValueError("non_iid doit être un booléen.")
    if (
        isinstance(non_iid_ratio, bool)
        or not isinstance(non_iid_ratio, (int, float))
        or not _is_finite(non_iid_ratio)
        or not 0.5 <= non_iid_ratio <= 1.0
    ):
        raise ValueError("non_iid_ratio doit être compris entre 0.5 et 1.0.")

    generator = torch.Generator().manual_seed(seed + client_id)
    features = torch.randn(num_samples, 4, generator=generator)
    labels = (features.sum(dim=1) > 0).long()

    if non_iid:
        dominant_class = client_id % 2
        dominant_count = int(num_samples * non_iid_ratio)
        target = torch.tensor(
            [dominant_class] * dominant_count
            + [1 - dominant_class] * (num_samples - dominant_count),
            dtype=torch.long,
        )
        target = target[torch.randperm(num_samples, generator=generator)]
        features[labels != target] *= -1
        labels = (features.sum(dim=1) > 0).long()

    return DataLoader(
        TensorDataset(features, labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )


def _is_finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
