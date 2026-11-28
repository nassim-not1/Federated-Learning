"""Tests de validation de la configuration du projet."""

from pathlib import Path

import pytest

from d4.config import Settings, load_project_config


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    """Charge une configuration indépendante pour chaque test."""

    return load_project_config(
        PROJECT_DIR / "pyproject.toml"
    )


def test_valid_configuration(config):

    settings = Settings.from_config(config)

    assert settings.strategy == config["strategy"]
    assert settings.learning_rate == config["learning-rate"]
    assert settings.num_server_rounds == config["num-server-rounds"]


def test_load_project_config_reads_flower_defaults(config):

    assert config["local-epochs"] == 5
    assert config["results-dir"] == "d4-results"


def test_invalid_strategy(config):

    config["strategy"] = "fedsgd"

    with pytest.raises(ValueError, match="strategy"):
        Settings.from_config(config)


def test_invalid_num_server_rounds(config):

    config["num-server-rounds"] = 0

    with pytest.raises(ValueError, match="num-server-rounds"):
        Settings.from_config(config)


def test_invalid_learning_rate(config):

    config["learning-rate"] = 0

    with pytest.raises(ValueError, match="learning-rate"):
        Settings.from_config(config)


def test_invalid_data_configuration(config):

    config["non-iid-ratio"] = 0.4

    with pytest.raises(ValueError, match="non-iid-ratio"):
        Settings.from_config(config)


def test_invalid_train_fraction(config):

    config["fraction-train"] = 1.1

    with pytest.raises(ValueError, match="fraction-train"):
        Settings.from_config(config)


def test_zero_train_fraction(config):
    """Vérifie que l'entraînement ne peut pas être désactivé."""

    config["fraction-train"] = 0.0

    with pytest.raises(ValueError, match="fraction-train"):
        Settings.from_config(config)


def test_invalid_evaluate_fraction(config):

    config["fraction-evaluate"] = -0.1

    with pytest.raises(ValueError, match="fraction-evaluate"):
        Settings.from_config(config)


def test_invalid_dropout_client(config):

    config["simulate-dropout"] = True
    config["dropout-client"] = -1

    with pytest.raises(ValueError, match="dropout-client"):
        Settings.from_config(config)


def test_invalid_dropout_round(config):

    config["simulate-dropout"] = True
    config["dropout-round"] = config["num-server-rounds"] + 1

    with pytest.raises(ValueError, match="dropout-round"):
        Settings.from_config(config)


def test_empty_checkpoint_dir_when_enabled(config):

    config["checkpoint-dir"] = "   "

    with pytest.raises(ValueError, match="checkpoint-dir"):
        Settings.from_config(config)


def test_empty_results_dir_when_export_enabled(config):

    config["results-dir"] = ""

    with pytest.raises(ValueError, match="results-dir"):
        Settings.from_config(config)