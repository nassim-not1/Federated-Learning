"""Orchestration du run fédéré côté serveur."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid

from d4.checkpoint import save_global_model
from d4.config import Settings
from d4.federated.strategy_factory import create_strategy
from d4.learning.evaluation import create_global_evaluator
from d4.metrics import export_metrics
from d4.model import Net


def print_communication_summary(strategy: object) -> None:
    """Affiche le résumé final des communications mesurées."""

    history = strategy.communication_history
    total_bytes = strategy.cumulative_bytes
    total_duration = sum(row["round-duration"] for row in history)

    print("\n===== COMMUNICATION SUMMARY =====")
    print(f"Nombre de rounds : {len(history)}")
    print(f"Volume total : {total_bytes} octets")
    print(f"Volume total : {total_bytes / 1024:.2f} Kio")
    print(f"Durée cumulée : {total_duration:.2f} s")
    print("=================================\n")


def run_federated_learning(grid: Grid, context: Context) -> None:
    """Exécute un run Flower à partir de la configuration effective."""

    cfg = context.run_config
    settings = Settings.from_config(cfg)

    print("Configuration de l'expérience :")
    for key, value in cfg.items():
        print(f"  {key} : {value}")

    torch.manual_seed(settings.model_seed)
    global_model = Net()
    initial_arrays = ArrayRecord(global_model.state_dict())

    strategy = create_strategy(settings)
    train_config = ConfigRecord(settings.to_train_config())
    evaluate_fn = create_global_evaluator(settings)
    completed_rounds = []

    def on_round_end(server_round: int, result: object) -> bool:
        """Enregistre le round et collecte le monitoring activé."""

        completed_rounds.append(server_round)
        if settings.communication_monitoring:
            strategy.report_round(server_round, result)
        return False

    print(f"Démarrage de {settings.strategy}...")
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=train_config,
        num_rounds=settings.num_server_rounds,
        timeout=settings.round_timeout,
        evaluate_fn=evaluate_fn,
        should_stop=on_round_end,
    )

    if settings.communication_monitoring:
        print_communication_summary(strategy)

    global_model.load_state_dict(result.arrays.to_torch_state_dict())

    checkpoint_path = None
    if settings.save_global_model:
        checkpoint_path = save_global_model(
            model=global_model,
            config=cfg,
            run_id=context.run_id,
        )
        print("\n===== MODEL CHECKPOINT =====")
        print("Modèle global sauvegardé avec succès.")
        print(f"Chemin : {checkpoint_path}")
        print("============================\n")

    if settings.export_metrics:
        communication_history = (
            strategy.communication_history
            if settings.communication_monitoring
            else []
        )
        csv_path, json_path = export_metrics(
            result=result,
            config=cfg,
            run_id=context.run_id,
            communication_history=communication_history,
            completed_rounds=completed_rounds,
            checkpoint_path=checkpoint_path,
        )

        print("\n===== METRICS EXPORT =====")
        print("Métriques sauvegardées avec succès.")
        print(f"CSV  : {csv_path}")
        print(f"JSON : {json_path}")
        print("==========================\n")

    print("Apprentissage fédéré terminé.")
