import pytest

from d4.config import ClientTrainSettings
from d4.federated.dropout import should_dropout


@pytest.mark.parametrize(
    "enabled, client_id, server_round, expected",
    [
        (True, 1, 2, True),
        (True, 0, 2, False),
        (True, 1, 3, False),
        (False, 1, 2, False),
    ],
)
def test_should_dropout(
    client_config,
    enabled,
    client_id,
    server_round,
    expected,
):
    client_config.update(
        {
            "simulate-dropout": enabled,
            "dropout-client": 1,
            "dropout-round": 2,
            "server-round": server_round,
        }
    )
    settings = ClientTrainSettings.from_config(client_config)

    assert should_dropout(client_id, settings) is expected
