from pathlib import Path

import pytest

from d4.config import Settings, load_project_config


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def client_config():
    """Prépare les paramètres locaux reçus dans un message Flower."""

    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    settings = Settings.from_config(config)
    client_config = settings.to_train_config()
    client_config.update(
        {
            "server-round": 1,
            "num-samples": 16,
            "batch-size": 8,
            "local-epochs": 2,
            "simulate-dropout": False,
        }
    )
    return client_config
