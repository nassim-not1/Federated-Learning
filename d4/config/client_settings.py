"""Configuration d'entraînement reçue par un client."""

from collections.abc import Mapping
from dataclasses import dataclass

from d4.config.validation import validate_client_settings


@dataclass(frozen=True)
class ClientTrainSettings:
    """Paramètres nécessaires à l'entraînement local."""

    server_round: int

    local_epochs: int
    learning_rate: float
    batch_size: int

    num_samples: int
    non_iid: bool
    non_iid_ratio: float
    data_seed: int

    proximal_mu: float

    simulate_dropout: bool
    dropout_client: int
    dropout_round: int

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object],
    ) -> "ClientTrainSettings":
        """Construit et valide les réglages depuis un message Flower."""

        settings = cls(
            server_round=config["server-round"],
            local_epochs=config["local-epochs"],
            learning_rate=config["learning-rate"],
            batch_size=config["batch-size"],
            num_samples=config["num-samples"],
            non_iid=config["non-iid"],
            non_iid_ratio=config["non-iid-ratio"],
            data_seed=config["data-seed"],
            proximal_mu=config.get("proximal-mu", 0.0),
            simulate_dropout=config.get("simulate-dropout", False),
            dropout_client=config.get("dropout-client", 1),
            dropout_round=config.get("dropout-round", 2),
        )
        validate_client_settings(settings)
        return settings
