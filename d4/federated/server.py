"""Orchestration du run fédéré côté serveur."""

import logging

from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid

from d4.checkpoint import save_global_model
from d4.config import Settings
from d4.federated.strategy_factory import create_strategy
from d4.learning.backend import get_backend
from d4.learning.evaluation import create_global_evaluator
from d4.monitoring.exporter import export_metrics


logger = logging.getLogger(__name__)


def print_communication_summary(strategy: object) -> None:
    """Affiche le résumé des octets logiques comptés par Flower."""

    history = strategy.communication_history
    total_bytes = strategy.cumulative_bytes
    total_duration = sum(row.get("round-duration", 0) or 0 for row in history)
    logger.info(
        "Résumé communication : %s rounds mesurés, %s octets logiques "
        "ArrayRecord (%.2f Kio), %.2f s cumulées.",
        len(history),
        total_bytes,
        total_bytes / 1024,
        total_duration,
    )


def run_federated_learning(grid: Grid, context: Context) -> None:
    """Exécute un run Flower, exporte la progression et son statut final."""

    cfg = context.run_config
    settings = Settings.from_config(cfg)
    backend = get_backend(settings.learning_backend)
    global_model = backend.create_model(seed=settings.model_seed)
    initial_arrays = ArrayRecord(global_model.state_dict())
    strategy = create_strategy(settings)
    train_config = ConfigRecord(settings.to_train_config())
    evaluate_config = ConfigRecord(settings.to_evaluate_config())
    evaluate_fn = create_global_evaluator(settings)
    completed_rounds: list[int] = []
    last_result = None

    def export_progress(
        result,
        status: str,
        error: str | None = None,
        checkpoint_path=None,
    ) -> None:
        if settings.export_metrics:
            export_metrics(
                result=result,
                config=cfg,
                run_id=context.run_id,
                communication_history=(
                    strategy.communication_history if settings.communication_monitoring else []
                ),
                completed_rounds=completed_rounds,
                checkpoint_path=checkpoint_path,
                status=status,
                error=error,
            )

    def on_round_end(server_round: int, result: object) -> bool:
        """Persiste les métriques partielles sans modifier le résultat Flower."""

        nonlocal last_result
        last_result = result
        if settings.communication_monitoring:
            strategy.report_round(server_round, result)
            round_record = strategy.communication_history[-1]
            aggregated = round_record.get("aggregation-succeeded", False)
        else:
            aggregated = server_round in getattr(result, "train_metrics_clientapp", {})
        if aggregated:
            completed_rounds.append(server_round)
        export_progress(result, "running")
        logger.info(
            "Round %s terminé; agrégation=%s (%s/%s rounds retenus).",
            server_round,
            aggregated,
            len(completed_rounds),
            settings.num_server_rounds,
        )
        return False

    logger.info(
        "Démarrage du run Flower: stratégie=%s, backend=%s, rounds=%s.",
        settings.strategy,
        settings.learning_backend,
        settings.num_server_rounds,
    )
    export_progress(None, "running")
    try:
        result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            train_config=train_config,
            evaluate_config=evaluate_config,
            num_rounds=settings.num_server_rounds,
            timeout=settings.round_timeout,
            evaluate_fn=evaluate_fn,
            should_stop=on_round_end,
        )
    except KeyboardInterrupt:
        export_progress(last_result, "interrupted", "KeyboardInterrupt")
        logger.warning("Run Flower interrompu par l'utilisateur.")
        raise
    except Exception as error:
        export_progress(last_result, "failed", type(error).__name__)
        logger.exception("Échec du run Flower.")
        raise

    final_status = "completed" if len(completed_rounds) == settings.num_server_rounds else "failed"
    checkpoint_path = None
    if completed_rounds:
        result_arrays = getattr(result, "arrays", None)
        if result_arrays is not None:
            backend.load_state_dict(global_model, result_arrays.to_torch_state_dict())
            if settings.save_global_model:
                checkpoint_path = save_global_model(
                    model=global_model,
                    config=cfg,
                    run_id=context.run_id,
                    backend=settings.learning_backend,
                )
                logger.info("Checkpoint sauvegardé : %s", checkpoint_path)
    else:
        logger.error("Aucune agrégation réussie; aucun checkpoint n'est créé.")

    if settings.communication_monitoring:
        print_communication_summary(strategy)
    export_progress(result, final_status, checkpoint_path=checkpoint_path)
    if final_status == "completed":
        logger.info("Apprentissage fédéré terminé avec succès.")
    else:
        logger.error(
            "Run incomplet : %s agrégations réussies sur %s.",
            len(completed_rounds),
            settings.num_server_rounds,
        )
