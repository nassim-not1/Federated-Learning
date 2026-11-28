import subprocess
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from flwr.common.config import parse_config_args

from run_experiments import (
    _validate_result,
    _load_manifest,
    _new_campaign,
    _resume_settings,
    _write_manifest,
    build_run_config,
    extract_summary,
    write_run_config,
)
import run_experiments
from d4.config import load_project_config


def test_build_run_config():
    config = {
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": False,
        "num-server-rounds": 3,
    }

    result = build_run_config(config)

    assert "strategy='fedavg'" in result
    assert "non-iid=true" in result
    assert "simulate-dropout=false" in result
    assert "num-server-rounds=3" in result
    assert parse_config_args([result]) == config


def test_run_config_quotes_spaces_apostrophes_and_toml_double_quotes(tmp_path):
    config = {
        "strategy": "fedavg",
        "results-dir": "C:\\Users\\O'Neil\\D4 results",
    }
    parsed = parse_config_args([build_run_config(config)])
    assert parsed == config

    toml_path = tmp_path / "run.toml"
    config["results-dir"] = 'C:\\O\'Neil\\A "quoted" folder'
    write_run_config(toml_path, config)
    assert parse_config_args([str(toml_path)]) == config


def test_extract_summary():
    experiment = {
        "name": "E01_test",
        "strategy": "fedavg",
        "non-iid": False,
        "simulate-dropout": False,
    }
    result = {
        "run-id": "run-123",
        "completed-rounds": 1,
        "checkpoint-path": "checkpoint.pth",
        "rounds": [
            {
                "round": 0,
                "global-accuracy": 0.50,
                "global-loss": 0.70,
                "cumulative-bytes": 0,
                "round-duration": 0.5,
                "failed-clients": 0,
            },
            {
                "round": 1,
                "global-accuracy": 0.80,
                "global-loss": 0.50,
                "cumulative-bytes": 300,
                "round-duration": 1.5,
                "failed-clients": 1,
            },
        ],
    }

    summary = extract_summary(experiment, result)

    assert summary["experiment"] == "E01_test"
    assert summary["completed-rounds"] == 1
    assert summary["initial-accuracy"] == 0.50
    assert summary["final-accuracy"] == 0.80
    assert summary["accuracy-gain-pp"] == 30.0
    assert summary["total-bytes"] == 300
    assert summary["total-duration"] == 2.0
    assert summary["total-failures"] == 1


def test_result_validation_checks_client_counts_and_dropout_round():
    experiment = {"name": "E05", "simulate-dropout": True}
    config = {"num-server-rounds": 2, "dropout-round": 2}
    result = {
        "status": "completed",
        "completed-rounds": 2,
        "rounds": [
            {"round": 1, "selected-clients": 3, "successful-clients": 3},
            {"round": 2, "selected-clients": 3, "successful-clients": 2},
        ],
        "round-diagnostics": [
            {
                "round": 1,
                "aggregation-succeeded": True,
                "error-replies": 0,
                "missing-replies": 0,
                "model-reply-clients": 3,
                "received-replies": 3,
                "accepted-contributions": 3,
            },
            {
                "round": 2,
                "aggregation-succeeded": True,
                "error-replies": 1,
                "missing-replies": 0,
                "model-reply-clients": 2,
                "received-replies": 3,
                "accepted-contributions": 2,
                "error-details": ["Défaillance simulée du client; partition-id=1; server-round=2"],
            },
        ],
    }
    _validate_result(result, experiment, config, clients=3, dropout_client=1)
    result["rounds"][0]["selected-clients"] = 4
    with pytest.raises(RuntimeError, match="partitions sélectionnées"):
        _validate_result(result, experiment, config, clients=3, dropout_client=1)


def test_process_timeout_is_reported_without_claiming_remote_cancellation(monkeypatch, tmp_path):
    experiment = {
        "name": "E02_fedavg_non_iid",
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": False,
    }
    config = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    config.update(
        {
            "fraction-evaluate": 0.0,
            "centralized-evaluation": True,
            "communication-monitoring": True,
            "export-metrics": True,
            "save-global-model": True,
            "min-train-nodes": 2,
            "min-available-nodes": 2,
        }
    )
    monkeypatch.setattr(run_experiments, "_flower_executable", lambda: "flwr")
    mocked_run = Mock(side_effect=subprocess.TimeoutExpired("flwr", 1))
    monkeypatch.setattr(
        run_experiments.subprocess,
        "run",
        mocked_run,
    )
    with pytest.raises(RuntimeError, match="vérifié séparément"):
        run_experiments.run_experiment(
            experiment,
            "campaign-test",
            config,
            clients=2,
            dropout_client=1,
            attempt_dir=tmp_path / "attempt",
            process_timeout=1,
        )
    mocked_run.assert_called_once()
    assert mocked_run.call_args.kwargs["timeout"] == 1
    assert "shell" not in mocked_run.call_args.kwargs


def test_campaign_manifest_records_clients_and_resume_preserves_parameters(tmp_path):
    defaults = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    defaults["results-dir"] = str(tmp_path)
    args = SimpleNamespace(
        clients=3,
        rounds=2,
        dropout_client=1,
        process_timeout=600.0,
        quick=True,
    )
    campaign_dir, manifest = _new_campaign(defaults, args)
    manifest_path = campaign_dir / "manifest.json"
    _write_manifest(manifest_path, manifest)
    loaded_path, loaded = _load_manifest(campaign_dir)
    assert loaded_path == manifest_path
    assert loaded["parameters"]["clients"] == 3
    assert loaded["scenario-order"] == ["E02_fedavg_non_iid", "E04_fedprox_non_iid"]
    recovered = _resume_settings(
        loaded,
        SimpleNamespace(
            clients=None, rounds=None, dropout_client=None, process_timeout=None, quick=None
        ),
    )
    assert recovered[0:4] == (3, 2, 1, 600.0)
