"""Évaluation centralisée du modèle global Flower."""

from collections.abc import Callable

from flwr.app import ArrayRecord, MetricRecord
from torch.utils.data import DataLoader

from d4.config import Settings
from d4.data import load_data
from d4.model import Net
from d4.train import evaluate


def create_global_evaluator(
    settings: Settings,
) -> Callable[[int, ArrayRecord], MetricRecord] | None:
    """Construit la fonction d'évaluation globale, si elle est activée."""

    if not settings.centralized_evaluation:
        return None

    test_data = load_data(
        client_id=100000,
        num_samples=settings.test_num_samples,
        non_iid=False,
        batch_size=settings.test_batch_size,
        seed=settings.test_seed,
    )
    testloader = DataLoader(
        test_data.dataset,
        batch_size=settings.test_batch_size,
        shuffle=False,
    )

    print("Évaluation centralisée activée.")
    print(f"Observations de test : {len(testloader.dataset)}")

    def global_evaluate(
        server_round: int,
        arrays: ArrayRecord,
    ) -> MetricRecord:
        """Évalue les paramètres globaux d'un round."""

        model = Net()
        model.load_state_dict(arrays.to_torch_state_dict())
        loss, accuracy = evaluate(model, testloader)

        print(f"--- Évaluation globale : Round {server_round} ---")
        print(f"Global Loss : {loss:.4f}")
        print(f"Global Accuracy : {accuracy:.2%}")

        return MetricRecord({
            "global-loss": loss,
            "global-accuracy": accuracy,
            "num-examples": len(testloader.dataset),
        })

    return global_evaluate
