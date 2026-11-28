import pytest
import torch
from dataclasses import replace
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from d4.config import (
    ClientEvaluateSettings,
    ClientTrainSettings,
    Settings,
    load_project_config,
    validate_partition_id,
)
from d4.learning.backend import get_backend
from d4.learning.training import evaluate, train
from d4.federated.client import train_local


PROJECT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "node_config", [{}, {"partition-id": True}, {"partition-id": -1}, {"partition-id": 4}]
)
def test_invalid_partition_ids(node_config):
    with pytest.raises(ValueError):
        validate_partition_id(node_config, num_partitions=4)


def test_valid_partition_id_and_strict_partition_count():
    assert validate_partition_id({"partition-id": 3}, 4) == 3
    with pytest.raises(ValueError, match="num-partitions"):
        validate_partition_id({"partition-id": 0}, True)


def test_settings_reject_bool_for_integer_and_conflicting_aliases():
    config = load_project_config(PROJECT / "pyproject.toml")
    config["num-server-rounds"] = True
    with pytest.raises(ValueError, match="num-server-rounds"):
        Settings.from_config(config)

    config = load_project_config(PROJECT / "pyproject.toml")
    config["num_server_rounds"] = 4
    with pytest.raises(ValueError, match="contradictoires"):
        Settings.from_config(config)


def test_settings_check_derived_test_seed_range():
    config = load_project_config(PROJECT / "pyproject.toml")
    config["test-seed"] = 2**64 - 1
    with pytest.raises(ValueError, match=r"test-seed \+ offset"):
        Settings.from_config(config)


def test_public_dataclass_constructors_enforce_the_same_validation(client_config):
    settings = Settings.from_config(load_project_config(PROJECT / "pyproject.toml"))
    with pytest.raises(ValueError, match="batch-size"):
        replace(settings, batch_size=0)

    client_settings = ClientTrainSettings.from_config(client_config)
    with pytest.raises(ValueError, match="local-epochs"):
        replace(client_settings, local_epochs=True)

    with pytest.raises(ValueError, match="local-test-num-samples"):
        ClientEvaluateSettings(num_samples=True)


def test_evaluate_config_uses_explicit_defaults():
    settings = Settings.from_config(load_project_config(PROJECT / "pyproject.toml"))
    assert settings.to_evaluate_config() == {
        "learning-backend": "synthetic",
        "local-test-num-samples": 100,
        "local-test-seed": 42,
        "local-test-batch-size": 32,
    }
    assert ClientEvaluateSettings.from_config(None).num_samples == 100


def test_empty_loader_fails_before_train_or_evaluate():
    loader = DataLoader(
        TensorDataset(torch.empty((0, 2)), torch.empty((0,), dtype=torch.long)),
        batch_size=4,
        shuffle=False,
    )
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="aucune observation"):
        train(model, loader)
    with pytest.raises(ValueError, match="aucune observation"):
        evaluate(model, loader)


def test_unknown_backend_is_not_silently_replaced():
    with pytest.raises(ValueError, match="inconnu"):
        get_backend("har")


def test_client_orchestration_accepts_an_injected_three_class_backend(client_config):
    class ThreeClassBackend:
        name = "test-three-class"

        def create_model(self, seed):
            return nn.Linear(3, 3)

        def load_data(self, partition_id, *, num_samples, non_iid, batch_size, non_iid_ratio, seed):
            features = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            labels = torch.tensor([0, 1, 2])
            return DataLoader(TensorDataset(features, labels), batch_size=3)

        def load_state_dict(self, model, state):
            model.load_state_dict(state)

    settings = ClientTrainSettings.from_config(client_config)
    model, metrics = train_local(
        client_id=0,
        global_weights=ThreeClassBackend().create_model(42).state_dict(),
        settings=settings,
        backend=ThreeClassBackend(),
    )
    assert isinstance(model, nn.Linear)
    assert metrics["num-examples"] == 3
