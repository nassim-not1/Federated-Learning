"""Point d'entrée des clients Flower."""

import logging
from collections.abc import Mapping

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Error,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from d4.config import (
    ClientEvaluateSettings,
    ClientTrainSettings,
    validate_partition_id,
)
from d4.federated.client import evaluate_local, train_local
from d4.federated.dropout import should_dropout


app = ClientApp()
logger = logging.getLogger(__name__)


def _required_record(msg: Message, key: str, record_type: type):
    if not isinstance(msg.content, Mapping):
        raise ValueError("Le contenu du message Flower doit être une table de records.")
    if key not in msg.content:
        raise ValueError(f"Le message Flower ne contient pas le record {key!r}.")
    record = msg.content[key]
    if not isinstance(record, record_type):
        raise ValueError(f"Le record {key!r} a un type inattendu.")
    return record


def _error_reply(msg: Message, reason: str, code: int = 1001) -> Message:
    return Message(error=Error(code=code, reason=reason), reply_to=msg)


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Traite une demande d'entraînement du serveur."""

    try:
        client_id = validate_partition_id(context.node_config)
        config = _required_record(msg, "config", ConfigRecord)
        arrays = _required_record(msg, "arrays", ArrayRecord)
        settings = ClientTrainSettings.from_config(config)
    except (KeyError, TypeError, ValueError) as error:
        logger.warning("Requête d'entraînement Flower invalide: %s", error)
        return _error_reply(msg, "Requête d'entraînement invalide.")

    if should_dropout(client_id, settings):
        logger.info(
            "Défaillance simulée pour partition %s au round %s",
            client_id,
            settings.server_round,
        )
        return _error_reply(
            msg,
            f"Défaillance simulée du client; partition-id={client_id}; "
            f"server-round={settings.server_round}",
            code=1000,
        )

    try:
        global_weights = arrays.to_torch_state_dict()
        model, metrics = train_local(
            client_id=client_id,
            global_weights=global_weights,
            settings=settings,
        )
    except Exception:
        logger.exception("Échec local de l'entraînement pour la partition %s", client_id)
        return _error_reply(msg, "Échec de l'entraînement local.")

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord(metrics),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Évalue le modèle global sur la partition de test locale."""

    client_id = None
    try:
        client_id = validate_partition_id(context.node_config)
        arrays = _required_record(msg, "arrays", ArrayRecord)
        config = msg.content.get("config") if isinstance(msg.content, Mapping) else None
        if config is not None and not isinstance(config, ConfigRecord):
            raise ValueError("Le record config a un type inattendu.")
        settings = ClientEvaluateSettings.from_config(config)
        metrics = evaluate_local(
            client_id=client_id,
            global_weights=arrays.to_torch_state_dict(),
            settings=settings,
        )
    except (KeyError, TypeError, ValueError):
        logger.exception("Requête d'évaluation Flower invalide.")
        return _error_reply(msg, "Requête d'évaluation invalide.")
    except Exception:
        logger.exception("Échec local de l'évaluation pour la partition %s", client_id)
        return _error_reply(msg, "Échec de l'évaluation locale.")

    content = RecordDict({"metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)
