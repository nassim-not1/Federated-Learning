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
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config["strategy"] = strategy
    config["communication-monitoring"] = monitoring
    settings = Settings.from_config(config)

    result = create_strategy(settings)

    assert isinstance(result, expected_class)
