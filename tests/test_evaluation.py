from pathlib import Path

from flwr.app import ArrayRecord

from d4.config import Settings, load_project_config
from d4.learning.evaluation import create_global_evaluator
from d4.model import Net


PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_disabled_global_evaluation():
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config["centralized-evaluation"] = False
    settings = Settings.from_config(config)

    assert create_global_evaluator(settings) is None


def test_global_evaluation_is_stable_for_identical_weights():
    config = load_project_config(PROJECT_DIR / "pyproject.toml")
    config["test-num-samples"] = 32
    settings = Settings.from_config(config)
    evaluator = create_global_evaluator(settings)
    arrays = ArrayRecord(Net().state_dict())

    first = evaluator(1, arrays)
    second = evaluator(1, arrays)

    assert first["global-loss"] == second["global-loss"]
    assert first["global-accuracy"] == second["global-accuracy"]
    assert first["num-examples"] == second["num-examples"] == 32
