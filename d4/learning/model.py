"""Modèle de classification du backend synthétique historique."""

from torch import nn


class Net(nn.Module):
    """Petit MLP à quatre entrées et deux classes."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, inputs):
        return self.layers(inputs)
