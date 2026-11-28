from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d4.config import load_project_config
import d4.federated.server as server_module


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "monitoring, save_model",
    [
        (True, True),
        (False, True),
        (False, False),
    ],
)
def test_server_orchestration(
    monkeypatch,
    tmp_path,
    monitoring,
    save_model,
):
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config.update({
        "strategy": "fedavg",
        "communication-monitoring": monitoring,
        "save-global-model": save_model,
        "export-metrics": True,
        "centralized-evaluation": False,
    })

    model = Mock()
    model.state_dict.return_value = {"weights": [1.0]}
    monkeypatch.setattr(server_module, "Net", Mock(return_value=model))
    monkeypatch.setattr(
        server_module,
        "ArrayRecord",
        lambda state: ("arrays", state),
    )
    monkeypatch.setattr(
        server_module,
        "ConfigRecord",
        lambda values: values,
    )
    monkeypatch.setattr(server_module.torch, "manual_seed", Mock())

    strategy = Mock()
    strategy.communication_history = [{"round-duration": 1.25}]
    strategy.cumulative_bytes = 2048
    fake_result = SimpleNamespace(
        arrays=SimpleNamespace(to_torch_state_dict=lambda: {"weights": [2.0]})
    )

    def start(**kwargs):
        assert kwargs["num_rounds"] == config["num-server-rounds"]
        assert kwargs["evaluate_fn"] is None
        assert kwargs["train_config"]["local-epochs"] == config["local-epochs"]
        assert kwargs["should_stop"](1, SimpleNamespace()) is False
        return fake_result

    strategy.start.side_effect = start
    strategy.report_round = Mock()
    create_strategy = Mock(return_value=strategy)
    save_checkpoint = Mock(return_value=tmp_path / "checkpoint.pth")
    export = Mock(return_value=(tmp_path / "metrics.csv", tmp_path / "metrics.json"))
    monkeypatch.setattr(server_module, "create_strategy", create_strategy)
    monkeypatch.setattr(server_module, "save_global_model", save_checkpoint)
    monkeypatch.setattr(server_module, "export_metrics", export)

    context = SimpleNamespace(run_config=config, run_id=123)
    server_module.run_federated_learning(
        grid=Mock(),
        context=context,
    )

    create_strategy.assert_called_once()
    model.load_state_dict.assert_called_once_with({"weights": [2.0]})
    strategy.report_round.assert_called_once() if monitoring else strategy.report_round.assert_not_called()
    save_checkpoint.assert_called_once() if save_model else save_checkpoint.assert_not_called()
    export.assert_called_once()

    exported_kwargs = export.call_args.kwargs
    assert exported_kwargs["config"] is config
    assert exported_kwargs["completed_rounds"] == [1]
    if monitoring:
        assert exported_kwargs["communication_history"] == strategy.communication_history
    else:
        assert exported_kwargs["communication_history"] == []
    if save_model:
        assert exported_kwargs["checkpoint_path"] == tmp_path / "checkpoint.pth"
    else:
        assert exported_kwargs["checkpoint_path"] is None
