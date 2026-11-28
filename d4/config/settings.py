"""Configuration typée et chargement de la configuration du projet."""

from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
import tomllib

from d4.config.validation import validate_settings


@dataclass(frozen=True)
class Settings:
    """Configuration effective d'une expérience fédérée."""

    strategy: str
    num_server_rounds: int
    proximal_mu: float

    local_epochs: int
    learning_rate: float
    batch_size: int

    num_samples: int
    non_iid: bool
    non_iid_ratio: float

    model_seed: int
    data_seed: int

    fraction_train: float
    fraction_evaluate: float
    min_train_nodes: int
    min_evaluate_nodes: int
    min_available_nodes: int
    round_timeout: float

    simulate_dropout: bool
    dropout_client: int
    dropout_round: int

    centralized_evaluation: bool
    test_num_samples: int
    test_seed: int
    test_batch_size: int

    communication_monitoring: bool

    save_global_model: bool
    checkpoint_dir: str

    export_metrics: bool
    results_dir: str

    learning_backend: str = "synthetic"
    local_test_num_samples: int = 100
    local_test_seed: int = 42
    local_test_batch_size: int = 32

    def __post_init__(self) -> None:
        """Valide aussi les instances créées directement par les appelants."""

        validate_settings(self)

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "Settings":
        """Construit et valide Settings depuis une configuration Flower/TOML."""

        values = {}
        for field in fields(cls):
            hyphenated_name = field.name.replace("_", "-")
            if hyphenated_name in config and field.name in config:
                if config[hyphenated_name] != config[field.name]:
                    raise ValueError(
                        f"Valeurs contradictoires pour {hyphenated_name} et son alias {field.name}."
                    )
                values[field.name] = config[hyphenated_name]
            elif hyphenated_name in config:
                values[field.name] = config[hyphenated_name]
            elif field.name in config:
                values[field.name] = config[field.name]
            elif field.default is not MISSING:
                values[field.name] = field.default
            else:
                raise KeyError(f"Paramètre de configuration manquant : {hyphenated_name}")

        settings = cls(**values)
        return settings

    def to_train_config(self) -> dict[str, object]:
        """Sélectionne les paramètres à transmettre aux clients Flower."""

        return {
            "local-epochs": self.local_epochs,
            "learning-rate": self.learning_rate,
            "batch-size": self.batch_size,
            "num-samples": self.num_samples,
            "non-iid": self.non_iid,
            "non-iid-ratio": self.non_iid_ratio,
            "data-seed": self.data_seed,
            "simulate-dropout": self.simulate_dropout,
            "dropout-client": self.dropout_client,
            "dropout-round": self.dropout_round,
            "learning-backend": self.learning_backend,
        }

    def to_evaluate_config(self) -> dict[str, object]:
        """Configuration explicite de l'évaluation locale Flower."""

        return {
            "learning-backend": self.learning_backend,
            "local-test-num-samples": self.local_test_num_samples,
            "local-test-seed": self.local_test_seed,
            "local-test-batch-size": self.local_test_batch_size,
        }


def load_project_config(path: str | Path) -> dict[str, object]:
    """Charge les valeurs par défaut de ``[tool.flwr.app.config]``."""

    project_path = Path(path)
    with project_path.open("rb") as file:
        document = tomllib.load(file)

    try:
        config = document["tool"]["flwr"]["app"]["config"]
    except KeyError as error:
        raise ValueError("Section [tool.flwr.app.config] absente du fichier TOML.") from error

    return dict(config)
