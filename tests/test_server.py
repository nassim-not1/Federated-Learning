import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d4.config import load_project_config
import d4.federated.server as server_module


PROJECT_DIR = Path(__file__).resolve().parents[1]


def _server_config(tmp_path, **overrides):
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config.update(
        {
            "strategy": "fedavg",
            "num-server-rounds": 1,
            "centralized-evaluation": False,
            "communication-monitoring": False,
            "export-metrics": True,
            "save-global-model": True,
            "results-dir": str(tmp_path),
        }
    )
    config.update(overrides)
    return config


def _configure_server(monkeypatch, config, *, start_error=None):
    model = Mock()
    model.state_dict.return_value = {"weights": [1.0]}
    backend = Mock()
    backend.create_model.return_value = model
    monkeypatch.setattr(server_module, "get_backend", Mock(return_value=backend))
    monkeypatch.setattr(
        server_module,
        "ArrayRecord",
        lambda state: SimpleNamespace(to_torch_state_dict=lambda: state),
    )
    monkeypatch.setattr(server_module, "ConfigRecord", lambda values: values)

    result = SimpleNamespace(
        arrays=SimpleNamespace(to_torch_state_dict=lambda: {"weights": [2.0]}),
        train_metrics_clientapp={1: {"train-loss": 0.5}},
        evaluate_metrics_clientapp={},
        evaluate_metrics_serverapp={},
    )
    strategy = Mock()
    strategy.communication_history = []
    strategy.cumulative_bytes = 0

    def start(**kwargs):
        if start_error is not None:
            raise start_error
        kwargs["should_stop"](1, result)
        return result

    strategy.start.side_effect = start
    monkeypatch.setattr(server_module, "create_strategy", Mock(return_value=strategy))
    return backend, strategy, result


def _final_metrics(tmp_path):
    files = list(tmp_path.rglob("metrics.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "monitoring, save_model",
    [(True, True), (False, True), (False, False)],
)
def test_server_orchestration(monkeypatch, tmp_path, monitoring, save_model):
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config.update(
        {
            "strategy": "fedavg",
            "communication-monitoring": monitoring,
            "save-global-model": save_model,
            "export-metrics": True,
            "centralized-evaluation": False,
            "num-server-rounds": 1,
        }
    )

    model = Mock()
    model.state_dict.return_value = {"weights": [1.0]}
    backend = Mock()
    backend.create_model.return_value = model
    monkeypatch.setattr(server_module, "get_backend", Mock(return_value=backend))
    monkeypatch.setattr(server_module, "ArrayRecord", lambda state: ("arrays", state))
    monkeypatch.setattr(server_module, "ConfigRecord", lambda values: values)

    strategy = Mock()
    strategy.communication_history = [
        {
            "round-duration": 1.25,
            "aggregation-succeeded": True,
        }
    ]
    strategy.cumulative_bytes = 2048
    fake_result = SimpleNamespace(
        arrays=SimpleNamespace(to_torch_state_dict=lambda: {"weights": [2.0]}),
        train_metrics_clientapp={1: {"train-loss": 0.5}},
    )

    def start(**kwargs):
        assert kwargs["num_rounds"] == config["num-server-rounds"]
        assert kwargs["evaluate_fn"] is None
        assert kwargs["train_config"]["local-epochs"] == config["local-epochs"]
        assert kwargs["evaluate_config"]["local-test-num-samples"] == 100
        assert kwargs["should_stop"](1, fake_result) is False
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
    server_module.run_federated_learning(grid=Mock(), context=context)

    create_strategy.assert_called_once()
    backend.load_state_dict.assert_called_once_with(model, {"weights": [2.0]})
    strategy.report_round.assert_called_once() if monitoring else strategy.report_round.assert_not_called()
    save_checkpoint.assert_called_once() if save_model else save_checkpoint.assert_not_called()
    assert export.call_count == 3
    assert export.call_args.kwargs["status"] == "completed"
    assert export.call_args.kwargs["config"] is config
    assert export.call_args.kwargs["completed_rounds"] == [1]
    if monitoring:
        assert export.call_args.kwargs["communication_history"] == strategy.communication_history
    else:
        assert export.call_args.kwargs["communication_history"] == []
    if save_model:
        assert export.call_args.kwargs["checkpoint_path"] == tmp_path / "checkpoint.pth"
    else:
        assert export.call_args.kwargs["checkpoint_path"] is None


def test_server_skips_checkpoint_when_no_round_aggregates(monkeypatch, tmp_path):
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config.update(
        {
            "num-server-rounds": 1,
            "save-global-model": True,
            "centralized-evaluation": False,
        }
    )
    model = Mock()
    model.state_dict.return_value = {"weights": [1.0]}
    backend = Mock()
    backend.create_model.return_value = model
    monkeypatch.setattr(server_module, "get_backend", Mock(return_value=backend))
    monkeypatch.setattr(server_module, "ArrayRecord", lambda state: state)
    monkeypatch.setattr(server_module, "ConfigRecord", lambda values: values)
    strategy = Mock()
    strategy.communication_history = [{"aggregation-succeeded": False}]
    strategy.cumulative_bytes = 0
    strategy.start.side_effect = lambda **kwargs: (
        kwargs["should_stop"](
            1,
            SimpleNamespace(
                arrays=SimpleNamespace(to_torch_state_dict=lambda: {"weights": [9.0]}),
                train_metrics_clientapp={},
            ),
        ),
        SimpleNamespace(arrays=None),
    )[1]
    monkeypatch.setattr(server_module, "create_strategy", Mock(return_value=strategy))
    save_checkpoint = Mock()
    monkeypatch.setattr(server_module, "save_global_model", save_checkpoint)
    monkeypatch.setattr(server_module, "export_metrics", Mock())

    server_module.run_federated_learning(
        grid=Mock(), context=SimpleNamespace(run_config=config, run_id=1)
    )

    save_checkpoint.assert_not_called()


def test_checkpoint_error_exports_failed_status_and_partial_metrics(monkeypatch, tmp_path):
    config = _server_config(tmp_path)
    _configure_server(monkeypatch, config)
    checkpoint_error = OSError("test: disque indisponible")
    monkeypatch.setattr(server_module, "save_global_model", Mock(side_effect=checkpoint_error))

    with pytest.raises(OSError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=123)
        )

    assert raised.value is checkpoint_error
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "failed"
    assert payload["error"] == "OSError"
    assert payload["completed-rounds"] == 1
    assert payload["completed-round-ids"] == [1]
    assert payload["checkpoint-path"] is None


def test_strategy_start_error_exports_failed_status(monkeypatch, tmp_path):
    config = _server_config(tmp_path, **{"save-global-model": False})
    start_error = RuntimeError("strategy failed")
    _configure_server(monkeypatch, config, start_error=start_error)

    with pytest.raises(RuntimeError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=124)
        )

    assert raised.value is start_error
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "failed"
    assert payload["error"] == "RuntimeError"
    assert payload["completed-rounds"] == 0


def test_global_weight_load_error_exports_failed_status(monkeypatch, tmp_path):
    config = _server_config(tmp_path)
    backend, _, _ = _configure_server(monkeypatch, config)
    load_error = OSError("poids incompatibles")
    backend.load_state_dict.side_effect = load_error
    save_checkpoint = Mock()
    monkeypatch.setattr(server_module, "save_global_model", save_checkpoint)

    with pytest.raises(OSError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=125)
        )

    assert raised.value is load_error
    save_checkpoint.assert_not_called()
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "failed"
    assert payload["completed-round-ids"] == [1]
    assert payload["checkpoint-path"] is None


def test_final_export_error_is_propagated_and_retried_as_failed(monkeypatch, tmp_path):
    config = _server_config(tmp_path, **{"save-global-model": False})
    _configure_server(monkeypatch, config)
    original_export = server_module.export_metrics
    export_error = OSError("export final impossible")

    def export_with_failure(**kwargs):
        if kwargs["status"] == "completed":
            raise export_error
        return original_export(**kwargs)

    monkeypatch.setattr(server_module, "export_metrics", export_with_failure)

    with pytest.raises(OSError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=126)
        )

    assert raised.value is export_error
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "failed"
    assert payload["completed-rounds"] == 1
    assert payload["checkpoint-path"] is None


def test_final_export_error_keeps_a_checkpoint_that_was_saved(monkeypatch, tmp_path):
    config = _server_config(tmp_path)
    _configure_server(monkeypatch, config)
    checkpoint = tmp_path / "valid-checkpoint.pth"

    def save_checkpoint(**kwargs):
        checkpoint.write_bytes(b"checkpoint")
        return checkpoint

    monkeypatch.setattr(server_module, "save_global_model", save_checkpoint)
    original_export = server_module.export_metrics
    export_error = OSError("export final impossible")

    def export_with_failure(**kwargs):
        if kwargs["status"] == "completed":
            raise export_error
        return original_export(**kwargs)

    monkeypatch.setattr(server_module, "export_metrics", export_with_failure)

    with pytest.raises(OSError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=131)
        )

    assert raised.value is export_error
    assert checkpoint.read_bytes() == b"checkpoint"
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "failed"
    assert payload["checkpoint-path"] == str(checkpoint)


def test_diagnostic_export_error_does_not_mask_checkpoint_error(monkeypatch, tmp_path, caplog):
    config = _server_config(tmp_path)
    _configure_server(monkeypatch, config)
    checkpoint_error = OSError("checkpoint principal")
    secondary_error = OSError("export diagnostic secondaire")
    monkeypatch.setattr(server_module, "save_global_model", Mock(side_effect=checkpoint_error))
    original_export = server_module.export_metrics

    def export_with_secondary_failure(**kwargs):
        if kwargs["status"] == "failed":
            raise secondary_error
        return original_export(**kwargs)

    monkeypatch.setattr(server_module, "export_metrics", export_with_secondary_failure)

    with pytest.raises(OSError) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=127)
        )

    assert raised.value is checkpoint_error
    assert "erreur secondaire OSError" in caplog.text
    assert _final_metrics(tmp_path)["status"] == "running"


def test_keyboard_interrupt_during_strategy_exports_interrupted(monkeypatch, tmp_path):
    config = _server_config(tmp_path, **{"save-global-model": False})
    interruption = KeyboardInterrupt("arrêt utilisateur")
    _configure_server(monkeypatch, config, start_error=interruption)

    with pytest.raises(KeyboardInterrupt) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=128)
        )

    assert raised.value is interruption
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "interrupted"
    assert payload["completed-rounds"] == 0
    assert payload["checkpoint-path"] is None


def test_keyboard_interrupt_during_checkpoint_exports_interrupted(monkeypatch, tmp_path):
    config = _server_config(tmp_path)
    _configure_server(monkeypatch, config)
    interruption = KeyboardInterrupt("arrêt pendant finalisation")
    monkeypatch.setattr(server_module, "save_global_model", Mock(side_effect=interruption))

    with pytest.raises(KeyboardInterrupt) as raised:
        server_module.run_federated_learning(
            grid=Mock(), context=SimpleNamespace(run_config=config, run_id=129)
        )

    assert raised.value is interruption
    payload = _final_metrics(tmp_path)
    assert payload["status"] == "interrupted"
    assert payload["completed-rounds"] == 1
    assert payload["checkpoint-path"] is None


def test_export_and_checkpoint_disabled_create_no_files(monkeypatch, tmp_path):
    config = _server_config(
        tmp_path,
        **{"save-global-model": False, "export-metrics": False},
    )
    _configure_server(monkeypatch, config)
    save_checkpoint = Mock()
    export = Mock()
    monkeypatch.setattr(server_module, "save_global_model", save_checkpoint)
    monkeypatch.setattr(server_module, "export_metrics", export)

    server_module.run_federated_learning(
        grid=Mock(), context=SimpleNamespace(run_config=config, run_id=130)
    )

    save_checkpoint.assert_not_called()
    export.assert_not_called()
    assert list(tmp_path.rglob("metrics.json")) == []
