import pytest

from d4.config import ClientTrainSettings


def test_valid_client_settings(client_config):
    settings = ClientTrainSettings.from_config(client_config)

    assert settings.server_round == 1
    assert settings.local_epochs == 2
    assert settings.proximal_mu == 0.0


def test_client_settings_accepts_fedprox_mu(client_config):
    client_config["proximal-mu"] = 0.25

    settings = ClientTrainSettings.from_config(client_config)

    assert settings.proximal_mu == 0.25


@pytest.mark.parametrize(
    "key, value",
    [
        ("local-epochs", 0),
        ("proximal-mu", -0.1),
        ("non-iid", "true"),
        ("server-round", 0),
    ],
)
def test_invalid_client_settings(client_config, key, value):
    client_config[key] = value

    with pytest.raises(ValueError):
        ClientTrainSettings.from_config(client_config)
