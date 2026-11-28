"""Orchestration de l'apprentissage local des clients."""

from collections.abc import Mapping

from torch import Tensor, nn

from d4.config import (
    ClientEvaluateSettings,
    ClientTrainSettings,
    validate_partition_id,
    validate_seed_offset,
)
from d4.learning.backend import LearningBackend, get_backend
from d4.learning.training import evaluate as evaluate_fn
from d4.learning.training import train as train_fn


# Paramètres historiques du dataset de test local.
# Ils seront remplacés lors de l'intégration UCI HAR.
LOCAL_TEST_ID_OFFSET = 10000


def create_local_model(
    global_weights: Mapping[str, Tensor],
    backend: LearningBackend | None = None,
) -> nn.Module:
    """Crée un modèle local initialisé avec les poids du serveur."""

    backend = backend or get_backend()
    model = backend.create_model(seed=42)
    backend.load_state_dict(model, global_weights)
    return model


def train_local(
    client_id: int,
    global_weights: Mapping[str, Tensor],
    settings: ClientTrainSettings,
    backend: LearningBackend | None = None,
) -> tuple[nn.Module, dict[str, float | int]]:
    """Entraîne localement le modèle et retourne ses métriques."""

    partition_id = validate_partition_id({"partition-id": client_id})
    validate_seed_offset("data-seed", settings.data_seed, partition_id)
    backend = backend or get_backend(settings.learning_backend)
    model = create_local_model(global_weights, backend)
    trainloader = backend.load_data(
        partition_id=partition_id,
        num_samples=settings.num_samples,
        non_iid=settings.non_iid,
        batch_size=settings.batch_size,
        non_iid_ratio=settings.non_iid_ratio,
        seed=settings.data_seed,
    )

    train_fn(
        model,
        trainloader,
        epochs=settings.local_epochs,
        mu=settings.proximal_mu,
        learning_rate=settings.learning_rate,
    )
    loss, accuracy = evaluate_fn(model, trainloader)

    metrics: dict[str, float | int] = {
        "train-loss": loss,
        "train-accuracy": accuracy,
        "num-examples": len(trainloader.dataset),
    }
    return model, metrics


def evaluate_local(
    client_id: int,
    global_weights: Mapping[str, Tensor],
    settings: ClientEvaluateSettings | None = None,
    backend: LearningBackend | None = None,
) -> dict[str, float | int]:
    """Évalue le modèle global sur les données de test locales."""

    partition_id = validate_partition_id({"partition-id": client_id})
    settings = settings or ClientEvaluateSettings()
    validate_seed_offset(
        "local-test-seed",
        settings.seed,
        LOCAL_TEST_ID_OFFSET + partition_id,
    )
    backend = backend or get_backend(settings.learning_backend)
    model = create_local_model(global_weights, backend)
    testloader = backend.load_data(
        partition_id=LOCAL_TEST_ID_OFFSET + partition_id,
        num_samples=settings.num_samples,
        non_iid=False,
        batch_size=settings.batch_size,
        non_iid_ratio=0.9,
        seed=settings.seed,
    )
    loss, accuracy = evaluate_fn(model, testloader)

    return {
        "eval-loss": loss,
        "eval-accuracy": accuracy,
        "num-examples": len(testloader.dataset),
    }
