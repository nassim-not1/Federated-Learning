from types import SimpleNamespace

from flwr.app import ArrayRecord

from d4.communication import CommunicationMonitor
from d4.model import Net


def test_count_model_bytes():
    monitor = CommunicationMonitor.__new__(CommunicationMonitor)
    monitor.arrayrecord_key = "arrays"

    arrays = ArrayRecord(Net().state_dict())
    valid_message = SimpleNamespace(
        has_error=lambda: False,
        content={"arrays": arrays},
    )
    empty_message = SimpleNamespace(
        has_error=lambda: False,
        content={},
    )
    error_message = SimpleNamespace(has_error=lambda: True)

    messages = [valid_message, valid_message, empty_message, error_message]
    expected_bytes = 2 * arrays.count_bytes()

    assert monitor.count_model_bytes(messages) == expected_bytes
