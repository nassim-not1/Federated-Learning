import math

import torch

from d4.config import ClientTrainSettings
from d4.federated.client import evaluate_local, train_local
from d4.model import Net


def test_train_local(client_config):
    torch.manual_seed(42)
    global_model = Net()
    global_weights = global_model.state_dict()
    original_weights = {
        name: tensor.clone()
        for name, tensor in global_weights.items()
    }
    settings = ClientTrainSettings.from_config(client_config)

    local_model, metrics = train_local(
        client_id=0,
        global_weights=global_weights,
        settings=settings,
    )

    assert isinstance(local_model, Net)
    assert set(metrics) == {"train-loss", "train-accuracy", "num-examples"}
    assert math.isfinite(metrics["train-loss"])
    assert math.isfinite(metrics["train-accuracy"])
    assert metrics["num-examples"] == 16
    for name, tensor in global_weights.items():
        assert torch.equal(tensor, original_weights[name])


def test_evaluate_local_returns_finite_metrics():
    model = Net()

    metrics = evaluate_local(
        client_id=1,
        global_weights=model.state_dict(),
    )

    assert set(metrics) == {"eval-loss", "eval-accuracy", "num-examples"}
    assert math.isfinite(metrics["eval-loss"])
    assert math.isfinite(metrics["eval-accuracy"])
    assert metrics["num-examples"] == 100
