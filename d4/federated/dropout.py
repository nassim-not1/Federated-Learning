"""Politique de simulation des défaillances des clients."""

from d4.config import ClientTrainSettings


def should_dropout(client_id: int, settings: ClientTrainSettings) -> bool:
    """Indique si ce client doit échouer pendant ce round."""

    return (
        settings.simulate_dropout
        and client_id == settings.dropout_client
        and settings.server_round == settings.dropout_round
    )
