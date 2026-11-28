"""Évaluation centralisée du modèle global Flower."""

import logging
from collections.abc import Callable

from flwr.app import ArrayRecord, MetricRecord
from torch.utils.data import DataLoader

from d4.config import Settings
from d4.learning.backend import get_backend
from d4.learning.training import evaluate


logger = logging.getLogger(__name__)


def create_global_evaluator(
    settings: Settings,
) -> Callable[[int, ArrayRecord], MetricRecord] | None:
    """Construit la fonction d'évaluation globale, si elle est activée."""

    if not settings.centralized_evaluation:
        return None

    backend = get_backend(settings.learning_backend)
    test_data = backend.load_data(
        partition_id=100000,
        num_samples=settings.test_num_samples,
        non_iid=False,
        batch_size=settings.test_batch_size,
        non_iid_ratio=0.9,
        seed=settings.test_seed,
    )
    testloader = DataLoader(
        test_data.dataset,
        batch_size=settings.test_batch_size,
        shuffle=False,
    )

    logger.info(
        "Évaluation centralisée activée sur %s observations.",
        len(testloader.dataset),
    )

    def global_evaluate(
        server_round: int,
        arrays: ArrayRecord,
    ) -> MetricRecord:
        """Évalue les paramètres globaux d'un round."""

        model = backend.create_model(seed=settings.model_seed)
        backend.load_state_dict(model, arrays.to_torch_state_dict())
        loss, accuracy = evaluate(model, testloader)

        logger.info(
            "Évaluation globale round %s : loss=%.4f, accuracy=%.2f%%.",
            server_round,
            loss,
            accuracy * 100,
        )

        return MetricRecord(
            {
                "global-loss": loss,
                "global-accuracy": accuracy,
                "num-examples": len(testloader.dataset),
            }
        )

    return global_evaluate
