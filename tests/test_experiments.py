from run_experiments import build_run_config, extract_summary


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
