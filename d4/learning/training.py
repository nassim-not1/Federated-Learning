"""Entraînement et évaluation génériques de modèles PyTorch."""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader


def _validate_loader(loader: DataLoader) -> None:
    try:
        size = len(loader.dataset)
    except (AttributeError, TypeError):
        return
    if size == 0:
        raise ValueError("Le DataLoader ne contient aucune observation.")


def train(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int = 1,
    mu: float = 0.0,
    learning_rate: float = 0.01,
) -> None:
    """Entraîne un modèle avec SGD et le terme proximal FedProx optionnel."""

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs doit être un entier strictement positif.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not _is_finite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate doit être un nombre strictement positif et fini.")
    if isinstance(mu, bool) or not isinstance(mu, (int, float)) or not _is_finite(mu) or mu < 0:
        raise ValueError("mu doit être un nombre positif ou nul et fini.")
    _validate_loader(trainloader)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    model.train()
    global_params = [parameter.detach().clone() for parameter in model.parameters()]
    observed = 0

    for _ in range(epochs):
        for features, labels in trainloader:
            observed += int(labels.size(0))
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            if mu > 0:
                proximal_term = sum(
                    (local - initial).pow(2).sum()
                    for local, initial in zip(model.parameters(), global_params)
                )
                loss = loss + (mu / 2) * proximal_term
            loss.backward()
            optimizer.step()

    if observed == 0:
        raise ValueError("L'entraînement n'a traité aucune observation.")


def evaluate(model: nn.Module, testloader: DataLoader) -> tuple[float, float]:
    """Retourne la perte moyenne et la précision, avec garde sur données vides."""

    _validate_loader(testloader)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in testloader:
            outputs = model(features)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))

    if total == 0:
        raise ValueError("L'évaluation n'a traité aucune observation.")
    return total_loss / total, correct / total


def _is_finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
