import torch
import pytest

from flwr.app import ArrayRecord, ConfigRecord, Error, Message, Metadata, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg, FedProx

from d4.monitoring.communication import MonitoredFedAvg


def _instruction(node_id: int) -> Message:
    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord({"weight": torch.tensor([0.0])}),
                "config": ConfigRecord({"server-round": 1}),
            }
        ),
        metadata=Metadata(
            run_id=1,
            message_id=f"request-{node_id}",
            src_node_id=0,
            dst_node_id=node_id,
            reply_to_message_id="",
            group_id="round-1",
            created_at=0.0,
            ttl=60.0,
            message_type="train",
        ),
    )


def _reply(node_id: int, weight: float, examples: int) -> Message:
    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord({"weight": torch.tensor([weight])}),
                "metrics": MetricRecord(
                    {
                        "num-examples": examples,
                        "train-loss": weight,
                        "train-accuracy": weight / 5,
                    }
                ),
            }
        ),
        reply_to=_instruction(node_id),
    )


def test_flower_fedavg_and_fedprox_weighted_aggregation():
    replies = [_reply(1, 1.0, 2), _reply(2, 3.0, 6)]
    for strategy in (
        FedAvg(min_train_nodes=1, min_available_nodes=1),
        FedProx(min_train_nodes=1, min_available_nodes=1, proximal_mu=0.25),
    ):
        arrays, metrics = strategy.aggregate_train(1, replies)
        assert torch.equal(
            arrays.to_torch_state_dict()["weight"],
            torch.tensor([2.5]),
        )
        assert metrics["train-loss"] == 2.5
        assert metrics["train-accuracy"] == pytest.approx(0.5)


def test_monitor_counts_only_contributions_in_a_successful_aggregation():
    strategy = MonitoredFedAvg(min_train_nodes=1, min_available_nodes=1)
    strategy.selected_clients = 3
    replies = [
        _reply(1, 2.0, 4),
        Message(error=Error(code=1000, reason="simulated"), reply_to=_instruction(2)),
    ]

    arrays, _ = strategy.aggregate_train(1, replies)

    assert arrays is not None
    assert strategy.model_reply_clients == 1
    assert strategy.received_replies == 2
    assert strategy.error_replies == 1
    assert len(strategy.error_details) == 1
    assert strategy.missing_replies == 1
    assert strategy.aggregation_succeeded is True
    assert strategy.successful_clients == 1
    assert strategy.failed_clients == 2


def test_monitor_marks_empty_aggregation_as_failed():
    strategy = MonitoredFedAvg(min_train_nodes=1, min_available_nodes=1)
    strategy.selected_clients = 2
    replies = [
        Message(error=Error(code=1000, reason="simulated"), reply_to=_instruction(1)),
        Message(error=Error(code=1000, reason="simulated"), reply_to=_instruction(2)),
    ]

    arrays, metrics = strategy.aggregate_train(1, replies)

    assert arrays is None
    assert metrics is None
    assert strategy.aggregation_succeeded is False
    assert strategy.successful_clients == 0
    assert strategy.failed_clients == 2


def test_monitor_round_callback_is_idempotent():
    strategy = MonitoredFedAvg(min_train_nodes=1, min_available_nodes=1)
    strategy.round_start_time = 0.0
    strategy.selected_clients = 1
    strategy.successful_clients = 1
    strategy.aggregation_succeeded = True
    result = type("Result", (), {"evaluate_metrics_serverapp": {}})()

    assert strategy.report_round(1, result) is False
    first_total = strategy.cumulative_bytes
    assert strategy.report_round(1, result) is False

    assert len(strategy.communication_history) == 1
    assert strategy.cumulative_bytes == first_total
