"""Orchestration de l'apprentissage local des clients."""

from collections.abc import Mapping

from torch import Tensor, nn

from d4.config import ClientTrainSettings
from d4.data import load_data
from d4.model import Net
from d4.train import evaluate as evaluate_fn
from d4.train import train as train_fn


# Paramètres historiques du dataset de test local.
# Ils seront remplacés lors de l'intégration UCI HAR.
LOCAL_TEST_ID_OFFSET = 10000
LOCAL_TEST_NUM_SAMPLES = 100


def create_local_model(global_weights: Mapping[str, Tensor]) -> nn.Module:
    """Crée un modèle local initialisé avec les poids du serveur."""

    model = Net()
    model.load_state_dict(global_weights)
    return model


def train_local(
    client_id: int,
    global_weights: Mapping[str, Tensor],
    settings: ClientTrainSettings,
) -> tuple[nn.Module, dict[str, float | int]]:
    """Entraîne localement le modèle et retourne ses métriques."""

    model = create_local_model(global_weights)
    trainloader = load_data(
        client_id=client_id,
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
) -> dict[str, float | int]:
    """Évalue le modèle global sur les données de test locales."""

    model = create_local_model(global_weights)
    testloader = load_data(
        client_id=LOCAL_TEST_ID_OFFSET + client_id,
        num_samples=LOCAL_TEST_NUM_SAMPLES,
    )
    loss, accuracy = evaluate_fn(model, testloader)

    return {
        "eval-loss": loss,
        "eval-accuracy": accuracy,
        "num-examples": len(testloader.dataset),
    }
