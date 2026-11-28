"""Point d'entrée des clients Flower."""

from flwr.app import (
    ArrayRecord,
    Context,
    Error,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from d4.config import ClientTrainSettings
from d4.federated.client import evaluate_local, train_local
from d4.federated.dropout import should_dropout


app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Traite une demande d'entraînement du serveur."""

    client_id = context.node_config["partition-id"]
    config = msg.content["config"]
    settings = ClientTrainSettings.from_config(config)

    if should_dropout(client_id, settings):
        print(
            f"Client {client_id} : défaillance simulée "
            f"au round {settings.server_round}"
        )
        return Message(
            error=Error(
                code=1000,
                reason="Défaillance simulée du client",
            ),
            reply_to=msg,
        )

    global_weights = msg.content["arrays"].to_torch_state_dict()
    model, metrics = train_local(
        client_id=client_id,
        global_weights=global_weights,
        settings=settings,
    )

    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord(metrics),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Évalue le modèle global sur la partition de test locale."""

    client_id = context.node_config["partition-id"]
    global_weights = msg.content["arrays"].to_torch_state_dict()
    metrics = evaluate_local(
        client_id=client_id,
        global_weights=global_weights,
    )

    content = RecordDict({"metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)
