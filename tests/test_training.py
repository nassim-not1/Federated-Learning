import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from d4.train import evaluate, train


def create_test_model():
    model = nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    return model


def create_test_loader():
    X = torch.tensor(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
        ]
    )
    y = torch.tensor([1, 0])
    return DataLoader(
        TensorDataset(X, y),
        batch_size=2,
        shuffle=False,
    )


def test_training_improves_model():
    model = create_test_model()
    loader = create_test_loader()

    initial_loss, initial_accuracy = evaluate(model, loader)
    train(model, loader, epochs=20, mu=0.0, learning_rate=0.1)
    final_loss, final_accuracy = evaluate(model, loader)

    assert final_loss < initial_loss
    assert final_accuracy > initial_accuracy


def test_fedprox_term_influences_training():
    loader = create_test_loader()
    fedavg_model = create_test_model()
    fedprox_model = create_test_model()

    train(fedavg_model, loader, epochs=2, mu=0.0, learning_rate=0.1)
    train(fedprox_model, loader, epochs=2, mu=1.0, learning_rate=0.1)

    assert any(
        not torch.equal(fedavg_param, fedprox_param)
        for fedavg_param, fedprox_param in zip(
            fedavg_model.parameters(), fedprox_model.parameters()
        )
    )
