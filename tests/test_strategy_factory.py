"""Tests de la création des stratégies fédérées."""

from pathlib import Path

import pytest

from flwr.serverapp.strategy import FedAvg, FedProx

from d4.communication import MonitoredFedAvg, MonitoredFedProx
from d4.config import Settings, load_project_config
from d4.federated.strategy_factory import create_strategy


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "strategy, monitoring, expected_class",
    [
        ("fedavg", False, FedAvg),
        ("fedavg", True, MonitoredFedAvg),
        ("fedprox", False, FedProx),
        ("fedprox", True, MonitoredFedProx),
    ],
)
def test_create_strategy(strategy, monitoring, expected_class):
    """Vérifie les quatre combinaisons de stratégies."""

    # Charger la configuration de référence.
    config = load_project_config(
        PROJECT_DIR / "pyproject.toml"
    )

    # Appliquer les paramètres du scénario testé.
    config["strategy"] = strategy
    config["communication-monitoring"] = monitoring

    # Construire et valider la configuration.
    settings = Settings.from_config(config)

    # Créer la stratégie avec la Factory.
    result = create_strategy(settings)

    # Vérifier la classe exacte, sans accepter les sous-classes.
    assert type(result) is expected_class