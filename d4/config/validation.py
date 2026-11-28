"""Validation centralisée des paramètres D4."""

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from d4.config.settings import Settings


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} doit être un entier.")


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} doit être un booléen.")


def _require_finite_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} doit être un nombre.")
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être un nombre fini.")


def validate_settings(settings: "Settings") -> None:
    """Vérifie la cohérence d'une configuration effective."""

    if settings.strategy not in {"fedavg", "fedprox"}:
        raise ValueError(
            "strategy doit être 'fedavg' ou 'fedprox'."
        )

    _require_int("num-server-rounds", settings.num_server_rounds)
    if settings.num_server_rounds <= 0:
        raise ValueError(
            "num-server-rounds doit être strictement positif."
        )

    _require_finite_number("proximal-mu", settings.proximal_mu)
    if settings.proximal_mu < 0:
        raise ValueError("proximal-mu doit être positif ou nul.")

    _require_int("local-epochs", settings.local_epochs)
    if settings.local_epochs <= 0:
        raise ValueError("local-epochs doit être strictement positif.")

    _require_finite_number("learning-rate", settings.learning_rate)
    if settings.learning_rate <= 0:
        raise ValueError("learning-rate doit être strictement positif.")

    _require_int("batch-size", settings.batch_size)
    if settings.batch_size <= 0:
        raise ValueError("batch-size doit être strictement positif.")

    _require_int("num-samples", settings.num_samples)
    if settings.num_samples <= 0:
        raise ValueError("num-samples doit être strictement positif.")

    _require_bool("non-iid", settings.non_iid)
    _require_finite_number("non-iid-ratio", settings.non_iid_ratio)
    if not 0.5 <= settings.non_iid_ratio <= 1.0:
        raise ValueError(
            "non-iid-ratio doit être compris entre 0.5 et 1.0."
        )

    for name, value in (
        ("model-seed", settings.model_seed),
        ("data-seed", settings.data_seed),
        ("test-seed", settings.test_seed),
    ):
        _require_int(name, value)

    for name, value in (
        ("fraction-train", settings.fraction_train),
        ("fraction-evaluate", settings.fraction_evaluate),
    ):
        _require_finite_number(name, value)
        if not 0 <= value <= 1:
            raise ValueError(
                f"{name} doit être compris entre 0 et 1."
            )

    for name, value in (
        ("min-train-nodes", settings.min_train_nodes),
        ("min-evaluate-nodes", settings.min_evaluate_nodes),
        ("min-available-nodes", settings.min_available_nodes),
    ):
        _require_int(name, value)
        if value < 1:
            raise ValueError(
                f"{name} doit être supérieur ou égal à 1."
            )

    if settings.min_train_nodes > settings.min_available_nodes:
        raise ValueError(
            "min-train-nodes ne peut pas dépasser min-available-nodes."
        )
    if (
        settings.fraction_evaluate > 0
        and settings.min_evaluate_nodes > settings.min_available_nodes
    ):
        raise ValueError(
            "min-evaluate-nodes ne peut pas dépasser "
            "min-available-nodes lorsque l'évaluation est active."
        )

    _require_finite_number("round-timeout", settings.round_timeout)
    if settings.round_timeout <= 0:
        raise ValueError("round-timeout doit être strictement positif.")

    _require_bool("simulate-dropout", settings.simulate_dropout)
    _require_int("dropout-client", settings.dropout_client)
    _require_int("dropout-round", settings.dropout_round)
    if settings.simulate_dropout:
        if settings.dropout_client < 0:
            raise ValueError(
                "dropout-client doit être positif ou nul."
            )
        if not 1 <= settings.dropout_round <= settings.num_server_rounds:
            raise ValueError(
                "dropout-round doit correspondre "
                "à un round de l'expérience."
            )

    _require_bool(
        "centralized-evaluation",
        settings.centralized_evaluation,
    )
    _require_int("test-num-samples", settings.test_num_samples)
    if settings.test_num_samples <= 0:
        raise ValueError(
            "test-num-samples doit être strictement positif."
        )
    _require_int("test-batch-size", settings.test_batch_size)
    if settings.test_batch_size <= 0:
        raise ValueError(
            "test-batch-size doit être strictement positif."
        )

    _require_bool(
        "communication-monitoring",
        settings.communication_monitoring,
    )
    _require_bool("save-global-model", settings.save_global_model)
    _require_bool("export-metrics", settings.export_metrics)

    if not isinstance(settings.checkpoint_dir, str):
        raise ValueError("checkpoint-dir doit être une chaîne de caractères.")
    if settings.save_global_model and not settings.checkpoint_dir.strip():
        raise ValueError("checkpoint-dir ne doit pas être vide.")

    if not isinstance(settings.results_dir, str):
        raise ValueError("results-dir doit être une chaîne de caractères.")
    if settings.export_metrics and not settings.results_dir.strip():
        raise ValueError("results-dir ne doit pas être vide.")
