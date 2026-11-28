import torch

from d4.model import Net


def test_model_output_shape():
    model = Net()
    X = torch.randn(32, 4)

    outputs = model(X)

    assert outputs.shape == (32, 2)
    assert torch.isfinite(outputs).all()
