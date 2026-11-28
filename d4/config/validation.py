"""Validation centralisée des paramètres D4."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from d4.config.settings import Settings
    from d4.config.client_settings import ClientTrainSettings


TORCH_SEED_MIN = -(2**63)
TORCH_SEED_MAX = 2**64 - 1


def _is_finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _require_int(name: str, value: object) -> None:
    """Vérifie que la valeur est un entier."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} doit être un entier.")


def _require_bool(name: str, value: object) -> None:
    """Vérifie que la valeur est un booléen."""

    if not isinstance(value, bool):
        raise ValueError(f"{name} doit être un booléen.")


def _require_finite_number(name: str, value: object) -> None:
    """Vérifie que la valeur est un nombre fini."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} doit être un nombre.")

    if not _is_finite(value):
        raise ValueError(f"{name} doit être un nombre fini.")


def _require_positive_int(name: str, value: object) -> None:
    _require_int(name, value)
    if value <= 0:
        raise ValueError(f"{name} doit être strictement positif.")


def _require_positive_number(name: str, value: object) -> None:
    _require_finite_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} doit être strictement positif.")


def _require_nonnegative_number(name: str, value: object) -> None:
    _require_finite_number(name, value)
    if value < 0:
        raise ValueError(f"{name} doit être positif ou nul.")


def _require_non_iid_ratio(value: object) -> None:
    _require_finite_number("non-iid-ratio", value)
    if not 0.5 <= value <= 1.0:
        raise ValueError("non-iid-ratio doit être compris entre 0.5 et 1.0.")


def _require_torch_seed(name: str, value: object, offset: int = 0) -> None:
    _require_int(name, value)
    _require_int(f"{name} offset", offset)
    derived_seed = value + offset
    if not TORCH_SEED_MIN <= derived_seed <= TORCH_SEED_MAX:
        raise ValueError(
            f"{name} + offset doit être compris entre {TORCH_SEED_MIN} et {TORCH_SEED_MAX}."
        )


def validate_seed_offset(name: str, seed: object, offset: int) -> None:
    """Valide une graine après ajout d'un identifiant de partition."""

    _require_torch_seed(name, seed, offset)


def validate_partition_id(
    node_config: Mapping[str, object],
    num_partitions: int | None = None,
) -> int:
    """Extrait et valide l'identifiant de partition Flower."""

    if "partition-id" not in node_config:
        raise ValueError("node_config doit contenir partition-id.")

    partition_id = node_config["partition-id"]
    _require_int("partition-id", partition_id)
    if partition_id < 0:
        raise ValueError("partition-id doit être positif ou nul.")

    if num_partitions is not None:
        _require_positive_int("num-partitions", num_partitions)
        if partition_id >= num_partitions:
            raise ValueError("partition-id doit être inférieur au nombre de partitions.")

    return partition_id


def validate_settings(settings: "Settings") -> None:
    """Vérifie la cohérence d'une configuration effective."""

    # ==================================================
    # 1. STRATÉGIE FÉDÉRÉE
    # ==================================================

    if not isinstance(settings.strategy, str) or settings.strategy not in {"fedavg", "fedprox"}:
        raise ValueError("strategy doit être 'fedavg' ou 'fedprox'.")

    _require_positive_int("num-server-rounds", settings.num_server_rounds)
    _require_nonnegative_number("proximal-mu", settings.proximal_mu)

    # ==================================================
    # 2. ENTRAÎNEMENT LOCAL
    # ==================================================

    _require_positive_int("local-epochs", settings.local_epochs)
    _require_positive_number("learning-rate", settings.learning_rate)
    _require_positive_int("batch-size", settings.batch_size)

    # ==================================================
    # 3. CONFIGURATION DES DONNÉES
    # ==================================================

    _require_positive_int("num-samples", settings.num_samples)

    _require_bool("non-iid", settings.non_iid)

    _require_non_iid_ratio(settings.non_iid_ratio)

    # ==================================================
    # 4. REPRODUCTIBILITÉ
    # ==================================================

    for name, value in (
        ("model-seed", settings.model_seed),
        ("data-seed", settings.data_seed),
        ("test-seed", settings.test_seed),
    ):
        _require_torch_seed(name, value)
    _require_torch_seed("test-seed", settings.test_seed, offset=100_000)

    # ==================================================
    # 5. PARTICIPATION DES CLIENTS
    # ==================================================

    # L'entraînement doit obligatoirement être actif.
    _require_finite_number("fraction-train", settings.fraction_train)

    if not 0 < settings.fraction_train <= 1:
        raise ValueError("fraction-train doit être compris dans ]0, 1].")

    # L'évaluation fédérée peut être désactivée.
    _require_finite_number("fraction-evaluate", settings.fraction_evaluate)

    if not 0 <= settings.fraction_evaluate <= 1:
        raise ValueError("fraction-evaluate doit être compris entre 0 et 1.")

    # Vérification du nombre minimal de clients.
    for name, value in (
        ("min-train-nodes", settings.min_train_nodes),
        ("min-evaluate-nodes", settings.min_evaluate_nodes),
        ("min-available-nodes", settings.min_available_nodes),
    ):
        _require_int(name, value)

        if value < 1:
            raise ValueError(f"{name} doit être supérieur ou égal à 1.")

    if settings.min_train_nodes > settings.min_available_nodes:
        raise ValueError("min-train-nodes ne peut pas dépasser min-available-nodes.")

    if (
        settings.fraction_evaluate > 0
        and settings.min_evaluate_nodes > settings.min_available_nodes
    ):
        raise ValueError(
            "min-evaluate-nodes ne peut pas dépasser "
            "min-available-nodes lorsque l'évaluation est active."
        )

    # Vérification du délai maximal d'un round.
    _require_positive_number("round-timeout", settings.round_timeout)

    # ==================================================
    # 6. SIMULATION DES DÉFAILLANCES
    # ==================================================

    _require_bool("simulate-dropout", settings.simulate_dropout)

    _require_int("dropout-client", settings.dropout_client)

    _require_int("dropout-round", settings.dropout_round)
    if settings.dropout_client < 0:
        raise ValueError("dropout-client doit être positif ou nul.")
    _require_positive_int("dropout-round", settings.dropout_round)
    _require_torch_seed("local-test-seed", settings.local_test_seed)
    _require_torch_seed(
        "local-test-seed",
        settings.local_test_seed,
        offset=10_000 + settings.dropout_client,
    )

    if settings.simulate_dropout:
        if not 1 <= settings.dropout_round <= settings.num_server_rounds:
            raise ValueError("dropout-round doit correspondre à un round de l'expérience.")

    # ==================================================
    # 7. ÉVALUATION CENTRALISÉE
    # ==================================================

    _require_bool("centralized-evaluation", settings.centralized_evaluation)

    _require_positive_int("test-num-samples", settings.test_num_samples)
    _require_positive_int("test-batch-size", settings.test_batch_size)

    # ==================================================
    # 8. MONITORING
    # ==================================================

    _require_bool("communication-monitoring", settings.communication_monitoring)

    # ==================================================
    # 9. SAUVEGARDE DU MODÈLE
    # ==================================================

    _require_bool("save-global-model", settings.save_global_model)

    if not isinstance(settings.checkpoint_dir, str):
        raise ValueError("checkpoint-dir doit être une chaîne de caractères.")

    if settings.save_global_model and not settings.checkpoint_dir.strip():
        raise ValueError("checkpoint-dir ne doit pas être vide.")

    # ==================================================
    # 10. EXPORT DES MÉTRIQUES
    # ==================================================

    _require_bool("export-metrics", settings.export_metrics)

    if not isinstance(settings.results_dir, str):
        raise ValueError("results-dir doit être une chaîne de caractères.")

    if settings.export_metrics and not settings.results_dir.strip():
        raise ValueError("results-dir ne doit pas être vide.")

    if not isinstance(settings.learning_backend, str) or not settings.learning_backend.strip():
        raise ValueError("learning-backend doit être une chaîne non vide.")
    _require_positive_int("local-test-num-samples", settings.local_test_num_samples)
    _require_positive_int("local-test-batch-size", settings.local_test_batch_size)


def validate_client_settings(settings: "ClientTrainSettings") -> None:
    """Valide la configuration reçue par un client."""

    # Paramètres entiers strictement positifs.
    for name, value in (
        ("server-round", settings.server_round),
        ("local-epochs", settings.local_epochs),
        ("batch-size", settings.batch_size),
        ("num-samples", settings.num_samples),
    ):
        _require_positive_int(name, value)

    # Hyperparamètres d'entraînement.
    _require_positive_number("learning-rate", settings.learning_rate)
    _require_nonnegative_number("proximal-mu", settings.proximal_mu)

    # Configuration des données.
    _require_bool("non-iid", settings.non_iid)
    _require_torch_seed("data-seed", settings.data_seed)
    _require_non_iid_ratio(settings.non_iid_ratio)
    if not isinstance(settings.learning_backend, str) or not settings.learning_backend.strip():
        raise ValueError("learning-backend doit être une chaîne non vide.")

    # Simulation des défaillances.
    _require_bool("simulate-dropout", settings.simulate_dropout)

    _require_int("dropout-client", settings.dropout_client)
    if settings.dropout_client < 0:
        raise ValueError("dropout-client doit être positif ou nul.")
    _require_positive_int("dropout-round", settings.dropout_round)


@dataclass(frozen=True)
class ClientEvaluateSettings:
    """Paramètres transmis à un client pour l'évaluation locale."""

    learning_backend: str = "synthetic"
    num_samples: int = 100
    seed: int = 42
    batch_size: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.learning_backend, str) or not self.learning_backend.strip():
            raise ValueError("learning-backend doit être une chaîne non vide.")
        _require_positive_int("local-test-num-samples", self.num_samples)
        _require_positive_int("local-test-batch-size", self.batch_size)
        _require_torch_seed("local-test-seed", self.seed)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object] | None,
    ) -> "ClientEvaluateSettings":
        if config is None:
            values: Mapping[str, object] = {}
        elif isinstance(config, Mapping):
            values = config
        else:
            raise ValueError("La configuration d'évaluation doit être une table.")
        return cls(
            learning_backend=values.get("learning-backend", "synthetic"),
            num_samples=values.get("local-test-num-samples", 100),
            seed=values.get("local-test-seed", 42),
            batch_size=values.get("local-test-batch-size", 32),
        )
