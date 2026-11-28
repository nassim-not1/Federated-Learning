from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flwr.app import ArrayRecord, ConfigRecord, RecordDict

from d4.model import Net
import d4.client_app as client_app


@pytest.fixture
def context():
    """Simule le contexte d'un client Flower."""
    return SimpleNamespace(node_config={"partition-id": 1})


@pytest.fixture
def message_factory(monkeypatch):
    """Simule la création d'un message de réponse Flower."""
    factory = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(client_app, "Message", factory)
    return factory


def make_train_message(client_config):
    model = Net()
    return SimpleNamespace(
        content=RecordDict(
            {
                "arrays": ArrayRecord(model.state_dict()),
                "config": ConfigRecord(client_config),
            }
        )
    )


def test_train_adapter_returns_arrays_and_metrics(
    monkeypatch,
    client_config,
    context,
    message_factory,
):
    message = make_train_message(client_config)
    local_model = Net()
    train_local = Mock(
        return_value=(
            local_model,
            {
                "train-loss": 0.4,
                "train-accuracy": 0.8,
                "num-examples": 16,
            },
        )
    )
    monkeypatch.setattr(client_app, "train_local", train_local)

    response = client_app.train(message, context)

    train_local.assert_called_once()
    assert response.reply_to is message
    assert response.content["arrays"].to_torch_state_dict().keys() == (
        local_model.state_dict().keys()
    )
    assert response.content["metrics"]["train-loss"] == 0.4
    assert response.content["metrics"]["num-examples"] == 16
    assert "error" not in message_factory.call_args.kwargs


def test_train_adapter_returns_error_for_simulated_dropout(
    monkeypatch,
    client_config,
    context,
    message_factory,
):
    client_config.update(
        {
            "simulate-dropout": True,
            "dropout-client": 1,
            "dropout-round": 2,
            "server-round": 2,
        }
    )
    message = make_train_message(client_config)
    train_local = Mock()
    monkeypatch.setattr(client_app, "train_local", train_local)

    response = client_app.train(message, context)

    train_local.assert_not_called()
    assert response.reply_to is message
    assert response.error.code == 1000
    assert "Défaillance simulée du client" in response.error.reason
    assert "partition-id=1" in response.error.reason


def test_evaluate_adapter_returns_metrics(
    monkeypatch,
    context,
    message_factory,
):
    request = SimpleNamespace(
        content=RecordDict(
            {
                "arrays": ArrayRecord(Net().state_dict()),
            }
        )
    )
    evaluate_local = Mock(
        return_value={
            "eval-loss": 0.3,
            "eval-accuracy": 0.9,
            "num-examples": 100,
        }
    )
    monkeypatch.setattr(client_app, "evaluate_local", evaluate_local)

    response = client_app.evaluate(request, context)

    evaluate_local.assert_called_once()
    assert response.reply_to is request
    assert response.content["metrics"]["eval-loss"] == 0.3
    assert response.content["metrics"]["eval-accuracy"] == 0.9
    assert "arrays" not in response.content


def test_train_adapter_returns_flower_error_when_local_training_fails(
    monkeypatch,
    client_config,
    context,
    message_factory,
):
    message = make_train_message(client_config)
    monkeypatch.setattr(
        client_app,
        "train_local",
        Mock(side_effect=ValueError("empty local dataset")),
    )

    response = client_app.train(message, context)

    assert response.reply_to is message
    assert response.error.code == 1001
    assert response.error.reason == "Échec de l'entraînement local."


def test_train_adapter_rejects_missing_message_records(context, message_factory):
    message = SimpleNamespace(content=RecordDict({}))

    response = client_app.train(message, context)

    assert response.reply_to is message
    assert response.error.code == 1001
    assert response.error.reason == "Requête d'entraînement invalide."
