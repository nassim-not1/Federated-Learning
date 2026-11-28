import pytest
import torch

from d4.data import load_data


def test_data_reproducibility():
    loader1 = load_data(client_id=0, seed=42)
    loader2 = load_data(client_id=0, seed=42)

    X1, y1 = loader1.dataset.tensors
    X2, y2 = loader2.dataset.tensors

    assert torch.equal(X1, X2)
    assert torch.equal(y1, y2)


@pytest.mark.parametrize("client_id", [0, 1])
def test_non_iid_distribution(client_id):
    loader = load_data(
        client_id=client_id,
        num_samples=200,
        non_iid=True,
        non_iid_ratio=0.9,
    )
    X, y = loader.dataset.tensors

    assert X.shape == (200, 4)
    assert y.shape == (200,)

    dominant_class = client_id % 2
    assert (y == dominant_class).sum().item() == 180
    assert (y != dominant_class).sum().item() == 20


def test_invalid_num_samples():
    with pytest.raises(ValueError):
        load_data(client_id=0, num_samples=0)
