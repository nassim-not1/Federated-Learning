"""Création centralisée des stratégies Flower utilisées par D4."""

from flwr.serverapp.strategy import FedAvg, FedProx

from d4.monitoring.communication import MonitoredFedAvg, MonitoredFedProx
from d4.config import Settings


def create_strategy(settings: Settings) -> FedAvg | FedProx:
    """Crée la stratégie fédérée adaptée à la configuration."""

    common_config = {
        "fraction_train": settings.fraction_train,
        "fraction_evaluate": settings.fraction_evaluate,
        "min_train_nodes": settings.min_train_nodes,
        "min_evaluate_nodes": settings.min_evaluate_nodes,
        "min_available_nodes": settings.min_available_nodes,
        "weighted_by_key": "num-examples",
    }
    monitoring = settings.communication_monitoring

    if settings.strategy == "fedavg":
        strategy_class = MonitoredFedAvg if monitoring else FedAvg
        return strategy_class(**common_config)

    if settings.strategy == "fedprox":
        strategy_class = MonitoredFedProx if monitoring else FedProx
        return strategy_class(
            **common_config,
            proximal_mu=settings.proximal_mu,
        )

    raise ValueError(f"Stratégie inconnue : {settings.strategy}")
