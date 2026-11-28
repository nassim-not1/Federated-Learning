import csv
import json
from types import SimpleNamespace

from d4.metrics import CSV_FIELDS, collect_metrics, export_metrics, load_metrics_json


def create_fake_result():
    return SimpleNamespace(
        train_metrics_clientapp={
            1: {
                "train-accuracy": 0.85,
                "train-loss": 0.45,
            }
        },
        evaluate_metrics_clientapp={},
        evaluate_metrics_serverapp={
            0: {
                "global-accuracy": 0.50,
                "global-loss": 0.70,
                "num-examples": 100,
            },
            1: {
                "global-accuracy": 0.80,
                "global-loss": 0.50,
                "num-examples": 100,
            },
        },
    )


def create_config(results_dir):
    return {
        "strategy": "fedavg",
        "non-iid": False,
        "results-dir": str(results_dir),
    }


def create_communication_history():
    return [
        {
            "round": 1,
            "train-download-bytes": 100,
            "train-upload-bytes": 200,
            "eval-download-bytes": 0,
            "eval-upload-bytes": 0,
            "download-bytes": 100,
            "upload-bytes": 200,
            "total-bytes": 300,
            "cumulative-bytes": 300,
            "round-duration": 1.5,
            "selected-clients": 2,
            "successful-clients": 2,
            "failed-clients": 0,
        }
    ]


def test_collect_metrics():
    rows = collect_metrics(
        result=create_fake_result(),
        config={"strategy": "fedavg", "non-iid": False},
        run_id=123,
        communication_history=create_communication_history(),
        completed_rounds=[1],
    )

    assert [row["round"] for row in rows] == [0, 1]
    assert rows[1]["train-accuracy"] == 0.85
    assert rows[1]["global-accuracy"] == 0.80
    assert rows[1]["total-bytes"] == 300


def test_export_metrics_writes_csv_and_json(tmp_path):
    csv_path, json_path = export_metrics(
        result=create_fake_result(),
        config=create_config(tmp_path),
        run_id=123,
        communication_history=create_communication_history(),
        completed_rounds=[1],
        checkpoint_path=tmp_path / "global_fedavg_123.pth",
    )

    assert csv_path.exists()
    assert json_path.exists()

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert rows[1]["global-accuracy"] == "0.8"

    with json_path.open(encoding="utf-8") as file:
        payload = json.load(file)
    assert payload["run-id"] == "123"
    assert payload["schema-version"] == "1.0"
    assert payload["status"] == "completed"
    assert payload["checkpoint-path"].endswith("global_fedavg_123.pth")
    assert len(payload["rounds"]) == 2
    assert len(CSV_FIELDS) == 23
    assert len(rows[0]) == 23
    assert load_metrics_json(json_path) == payload


def test_metrics_reader_accepts_unversioned_export_and_rejects_future_version(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"rounds": []}', encoding="utf-8")
    assert load_metrics_json(path)["rounds"] == []

    path.write_text('{"schema-version":"99.0","rounds":[]}', encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="Version d'export"):
        load_metrics_json(path)


def test_metrics_reader_rejects_nonstandard_json_number(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"rounds": [], "metric": NaN}', encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="non standard"):
        load_metrics_json(path)
