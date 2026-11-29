import subprocess
import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from flwr.common.config import parse_config_args

from run_experiments import (
    RemoteRunStateUncertainError,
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


def test_flower_cli_failure_is_classified_as_remote_state_uncertain(monkeypatch, tmp_path):
    experiment = {
        "name": "E02_fedavg_non_iid",
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": False,
    }
    config = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    config.update({"min-train-nodes": 2, "min-available-nodes": 2})
    monkeypatch.setattr(run_experiments, "_flower_executable", lambda: "flwr")
    process_error = subprocess.CalledProcessError(2, ["flwr", "run"])
    monkeypatch.setattr(run_experiments.subprocess, "run", Mock(side_effect=process_error))

    with pytest.raises(RemoteRunStateUncertainError) as raised:
        run_experiments.run_experiment(
            experiment,
            "campaign-test",
            config,
            clients=2,
            dropout_client=1,
            attempt_dir=tmp_path / "attempt",
            process_timeout=30,
        )

    assert raised.value.failure_kind == "remote-state-uncertain"
    assert raised.value.__cause__ is process_error


def _campaign_defaults(monkeypatch, tmp_path):
    config = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    config["results-dir"] = str(tmp_path)
    monkeypatch.setattr(run_experiments, "load_project_config", lambda _: config)
    return config


def _wrapped_process_timeout():
    try:
        raise subprocess.TimeoutExpired("flwr", 1)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("timeout encapsulé par le validateur") from error


def _wrapped_process_timeout_error():
    try:
        _wrapped_process_timeout()
    except RuntimeError as error:
        return error
    raise AssertionError("Le timeout simulé devait lever une exception.")


def _successful_run_result(run_id="safe-run"):
    return {
        "run-id": run_id,
        "completed-rounds": 1,
        "checkpoint-path": None,
        "rounds": [
            {
                "round": 0,
                "global-accuracy": 0.5,
                "global-loss": 0.7,
                "cumulative-bytes": 0,
                "round-duration": 0.1,
                "failed-clients": 0,
            },
            {
                "round": 1,
                "global-accuracy": 0.8,
                "global-loss": 0.4,
                "cumulative-bytes": 100,
                "round-duration": 0.2,
                "failed-clients": 0,
            },
        ],
    }


def test_timeout_suspends_campaign_after_one_attempt_and_persists_manifest(monkeypatch, tmp_path):
    _campaign_defaults(monkeypatch, tmp_path)
    run_experiment = Mock(side_effect=lambda *args, **kwargs: _wrapped_process_timeout())
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--quick", "--rounds", "3"])

    assert exit_code != 0
    run_experiment.assert_called_once()
    manifests = list(tmp_path.glob("campaign_*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["remote-state-uncertain"] is True
    assert manifest["failure-kind"] == "process-timeout"
    failed_entry = manifest["scenarios"]["E02_fedavg_non_iid"]
    assert failed_entry["status"] == "failed"
    attempt = failed_entry["attempts"][-1]
    assert attempt["remote-state-uncertain"] is True
    assert attempt["failure-kind"] == "process-timeout"
    assert attempt["run-id"] is None
    assert manifest["scenarios"]["E04_fedprox_non_iid"]["attempts"] == []


def test_timeout_preserves_completed_scenarios_in_resumed_campaign(monkeypatch, tmp_path):
    defaults = _campaign_defaults(monkeypatch, tmp_path)
    args = SimpleNamespace(clients=2, rounds=3, dropout_client=1, process_timeout=600.0, quick=True)
    campaign_dir, manifest = _new_campaign(defaults, args)
    completed_name = manifest["scenario-order"][0]
    completed_entry = manifest["scenarios"][completed_name]
    completed_entry["status"] = "completed"
    completed_entry["summary"] = {"experiment": completed_name, "final-accuracy": 0.8}
    completed_entry["attempts"] = [{"attempt": 1, "status": "completed", "run-id": "already-done"}]
    _write_manifest(campaign_dir / "manifest.json", manifest)
    run_experiment = Mock(side_effect=lambda *args, **kwargs: _wrapped_process_timeout())
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--resume", str(campaign_dir)])

    assert exit_code != 0
    run_experiment.assert_called_once()
    updated = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated["scenarios"][completed_name] == completed_entry
    assert updated["remote-state-uncertain"] is True


def test_timeout_inside_continue_after_failure_stops_following_scenarios(monkeypatch, tmp_path):
    _campaign_defaults(monkeypatch, tmp_path)
    run_experiment = Mock(
        side_effect=[
            RuntimeError("erreur locale avant soumission"),
            _wrapped_process_timeout_error(),
        ]
    )
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main([])

    assert exit_code != 0
    assert run_experiment.call_count == 2
    manifests = list(tmp_path.glob("campaign_*/manifest.json"))
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["scenarios"]["E01_fedavg_iid"]["status"] == "failed"
    assert manifest["scenarios"]["E02_fedavg_non_iid"]["failure-kind"] == "process-timeout"
    assert manifest["scenarios"]["E03_fedprox_iid"]["attempts"] == []


@pytest.mark.parametrize(
    "remote_response",
    [
        subprocess.TimeoutExpired("flwr list", 1),
        SimpleNamespace(
            stdout=json.dumps({"success": True, "runs": [{"run-id": "other", "status": "running"}]})
        ),
    ],
    ids=["superlink-inaccessible", "another-run-active"],
)
def test_resume_blocks_when_remote_state_is_not_confirmed_idle(
    monkeypatch, tmp_path, remote_response
):
    defaults = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    defaults["results-dir"] = str(tmp_path)
    args = SimpleNamespace(clients=2, rounds=3, dropout_client=1, process_timeout=600.0, quick=True)
    campaign_dir, manifest = _new_campaign(defaults, args)
    manifest["status"] = "failed"
    manifest["remote-state-uncertain"] = True
    _write_manifest(campaign_dir / "manifest.json", manifest)
    mocked_subprocess = Mock()
    if isinstance(remote_response, BaseException):
        mocked_subprocess.side_effect = remote_response
    else:
        mocked_subprocess.return_value = remote_response
    run_experiment = Mock()
    monkeypatch.setattr(run_experiments, "_flower_executable", lambda: "flwr")
    monkeypatch.setattr(run_experiments.subprocess, "run", mocked_subprocess)
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--resume", str(campaign_dir)])

    assert exit_code != 0
    run_experiment.assert_not_called()
    mocked_subprocess.assert_called_once()
    assert mocked_subprocess.call_args.args[0][1:3] == ["list", run_experiments.SUPERLINK]
    assert all("stop" not in call.args[0] for call in mocked_subprocess.call_args_list)
    unchanged = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    assert unchanged["remote-state-uncertain"] is True


def test_resume_after_confirmed_idle_preserves_attempt_history(monkeypatch, tmp_path):
    defaults = load_project_config(Path(__file__).resolve().parents[1] / "pyproject.toml")
    defaults["results-dir"] = str(tmp_path)
    args = SimpleNamespace(clients=2, rounds=3, dropout_client=1, process_timeout=600.0, quick=True)
    campaign_dir, manifest = _new_campaign(defaults, args)
    first_name = manifest["scenario-order"][0]
    stale_entry = manifest["scenarios"][first_name]
    stale_entry.update(
        {
            "status": "running",
            "failure-kind": "process-timeout",
            "remote-state-uncertain": True,
            "attempts": [
                {
                    "attempt": 1,
                    "status": "running",
                    "run-id": None,
                    "failure-kind": "process-timeout",
                    "remote-state-uncertain": True,
                }
            ],
        }
    )
    manifest.update({"status": "failed", "remote-state-uncertain": True})
    _write_manifest(campaign_dir / "manifest.json", manifest)
    monkeypatch.setattr(run_experiments, "_flower_executable", lambda: "flwr")
    monkeypatch.setattr(
        run_experiments.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(stdout=json.dumps({"success": True, "runs": []}))),
    )

    def successful_attempt(experiment, *args, **kwargs):
        attempt = kwargs["attempt_dir"]
        return _successful_run_result(
            f"{experiment['name']}-new"
        ), attempt / "results" / "metrics.json"

    run_experiment = Mock(side_effect=successful_attempt)
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--resume", str(campaign_dir)])

    assert exit_code == 0
    assert run_experiment.call_count == 2
    updated = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated["status"] == "completed"
    assert updated["remote-state-uncertain"] is False
    first_attempts = updated["scenarios"][first_name]["attempts"]
    assert first_attempts[0]["remote-state-uncertain"] is True
    assert first_attempts[0]["remote-state-resolution"]["active-runs"] == 0
    assert first_attempts[0]["status"] == "interrupted"
    assert first_attempts[1]["status"] == "completed"


def test_user_interrupt_records_uncertain_remote_state(monkeypatch, tmp_path):
    _campaign_defaults(monkeypatch, tmp_path)
    interruption = KeyboardInterrupt()
    run_experiment = Mock(side_effect=interruption)
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--quick", "--rounds", "3"])

    assert exit_code == 130
    run_experiment.assert_called_once()
    manifests = list(tmp_path.glob("campaign_*/manifest.json"))
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["status"] == "interrupted"
    assert manifest["remote-state-uncertain"] is True
    attempt = manifest["scenarios"]["E02_fedavg_non_iid"]["attempts"][0]
    assert attempt["failure-kind"] == "user-interrupt"
    assert attempt["run-id"] is None


def test_known_local_error_keeps_normal_campaign_continuation(monkeypatch, tmp_path):
    _campaign_defaults(monkeypatch, tmp_path)

    def attempt(experiment, *args, **kwargs):
        if experiment["name"] == "E02_fedavg_non_iid":
            raise OSError("Flower executable unavailable before submission")
        return _successful_run_result(), kwargs["attempt_dir"] / "results" / "metrics.json"

    run_experiment = Mock(side_effect=attempt)
    monkeypatch.setattr(run_experiments, "run_experiment", run_experiment)

    exit_code = run_experiments.main(["--quick", "--rounds", "3"])

    assert exit_code == 1
    assert run_experiment.call_count == 2
    manifests = list(tmp_path.glob("campaign_*/manifest.json"))
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["remote-state-uncertain"] is False
    assert manifest["scenarios"]["E04_fedprox_non_iid"]["status"] == "completed"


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
