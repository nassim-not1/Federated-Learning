import torch

from d4.checkpoint import load_global_model, save_global_model
from d4.model import Net


def test_save_and_load_model(tmp_path):
    torch.manual_seed(42)
    original_model = Net()
    config = {
        "strategy": "fedavg",
        "checkpoint-dir": str(tmp_path),
    }

    filepath = save_global_model(
        model=original_model,
        config=config,
        run_id=123,
    )
    assert filepath.exists()

    restored_model = Net()
    restored_model, checkpoint = load_global_model(
        restored_model,
        filepath,
    )

    for original_param, restored_param in zip(
        original_model.parameters(), restored_model.parameters()
    ):
        assert torch.equal(original_param, restored_param)

    assert checkpoint["run_id"] == 123
    assert checkpoint["config"] == config
