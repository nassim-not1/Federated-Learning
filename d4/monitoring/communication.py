"""Mesures logiques des ArrayRecord transportés par Flower."""

import logging
from time import perf_counter

from flwr.serverapp.strategy import FedAvg, FedProx


logger = logging.getLogger(__name__)


class CommunicationMonitor:
    """Ajoute des mesures aux stratégies natives sans changer l'agrégation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.communication_history = []
        self.cumulative_bytes = 0
        self._reset_round_counters()
        self.round_start_time = perf_counter()
        self._round_reported = False

    def _reset_round_counters(self) -> None:
        self.train_download_bytes = 0
        self.train_upload_bytes = 0
        self.eval_download_bytes = 0
        self.eval_upload_bytes = 0
        self.selected_clients = 0
        self.model_reply_clients = 0
        self.received_replies = 0
        self.error_replies = 0
        self.error_details = []
        self.missing_replies = 0
        self.successful_clients = 0
        self.failed_clients = 0
        self.aggregation_succeeded = False
        self.aggregation_error = None

    def count_model_bytes(self, messages) -> int:
        """Compte la taille logique Flower des ArrayRecord, pas le trafic réseau."""

        return sum(
            arrays.count_bytes()
            for message in messages
            if not message.has_error()
            if (arrays := message.content.get(self.arrayrecord_key)) is not None
        )

    def configure_train(self, server_round, arrays, config, grid):
        self.round_start_time = perf_counter()
        self._round_reported = False
        self._reset_round_counters()
        messages = list(super().configure_train(server_round, arrays, config, grid))
        self.selected_clients = len(messages)
        self.train_download_bytes = self.count_model_bytes(messages)
        return messages

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        self.received_replies = len(replies)
        self.train_upload_bytes = self.count_model_bytes(replies)
        self.error_replies = sum(message.has_error() for message in replies)
        self.error_details = [message.error.reason for message in replies if message.has_error()]
        self.model_reply_clients = sum(
            not message.has_error() and message.content.get(self.arrayrecord_key) is not None
            for message in replies
        )
        self.missing_replies = max(0, self.selected_clients - len(replies))
        try:
            aggregate = super().aggregate_train(server_round, replies)
        except Exception as error:
            self.aggregation_succeeded = False
            self.aggregation_error = type(error).__name__
            self.successful_clients = 0
            self.failed_clients = self.selected_clients
            duration = perf_counter() - self.round_start_time
            download = self.train_download_bytes
            upload = self.train_upload_bytes
            self.cumulative_bytes += download + upload
            self.communication_history.append(
                {
                    "round": server_round,
                    "train-download-bytes": download,
                    "train-upload-bytes": upload,
                    "eval-download-bytes": 0,
                    "eval-upload-bytes": 0,
                    "download-bytes": download,
                    "upload-bytes": upload,
                    "total-bytes": download + upload,
                    "cumulative-bytes": self.cumulative_bytes,
                    "round-duration": duration,
                    "selected-clients": self.selected_clients,
                    "successful-clients": 0,
                    "failed-clients": self.selected_clients,
                    "model-reply-clients": self.model_reply_clients,
                    "received-replies": self.received_replies,
                    "accepted-contributions": 0,
                    "error-replies": self.error_replies,
                    "error-details": self.error_details,
                    "missing-replies": self.missing_replies,
                    "aggregation-succeeded": False,
                    "aggregation-error": type(error).__name__,
                    "communication-measurement": "logical_flower_arrayrecord_bytes",
                }
            )
            self._round_reported = True
            raise

        aggregate_arrays = aggregate[0] if aggregate else None
        self.aggregation_succeeded = aggregate_arrays is not None
        self.successful_clients = self.model_reply_clients if self.aggregation_succeeded else 0
        self.failed_clients = max(0, self.selected_clients - self.successful_clients)
        if not self.aggregation_succeeded:
            self.aggregation_error = "no_aggregate_arrays"
        return aggregate

    def configure_evaluate(self, server_round, arrays, config, grid):
        messages = list(super().configure_evaluate(server_round, arrays, config, grid))
        self.eval_download_bytes = self.count_model_bytes(messages)
        return messages

    def aggregate_evaluate(self, server_round, replies):
        replies = list(replies)
        self.eval_upload_bytes = self.count_model_bytes(replies)
        return super().aggregate_evaluate(server_round, replies)

    def report_round(self, server_round, result):
        if self._round_reported:
            return False
        duration = perf_counter() - self.round_start_time
        download = self.train_download_bytes + self.eval_download_bytes
        upload = self.train_upload_bytes + self.eval_upload_bytes
        total = download + upload
        self.cumulative_bytes += total
        metrics = {
            "round": server_round,
            "train-download-bytes": self.train_download_bytes,
            "train-upload-bytes": self.train_upload_bytes,
            "eval-download-bytes": self.eval_download_bytes,
            "eval-upload-bytes": self.eval_upload_bytes,
            "download-bytes": download,
            "upload-bytes": upload,
            "total-bytes": total,
            "cumulative-bytes": self.cumulative_bytes,
            "round-duration": duration,
            "selected-clients": self.selected_clients,
            "successful-clients": self.successful_clients,
            "failed-clients": self.failed_clients,
            "model-reply-clients": self.model_reply_clients,
            "received-replies": self.received_replies,
            "accepted-contributions": self.successful_clients,
            "error-replies": self.error_replies,
            "error-details": self.error_details,
            "missing-replies": self.missing_replies,
            "aggregation-succeeded": self.aggregation_succeeded,
            "aggregation-error": self.aggregation_error,
            "communication-measurement": "logical_flower_arrayrecord_bytes",
        }
        global_history = getattr(result, "evaluate_metrics_serverapp", {})
        global_metrics = global_history.get(server_round)
        if global_metrics is not None:
            metrics["global-accuracy"] = global_metrics.get("global-accuracy")
            metrics["global-loss"] = global_metrics.get("global-loss")
        self.communication_history.append(metrics)
        self._round_reported = True
        logger.info("Métriques du round %s : %s", server_round, metrics)
        return False


class MonitoredFedAvg(CommunicationMonitor, FedAvg):
    """FedAvg natif avec compteurs de communication D4."""


class MonitoredFedProx(CommunicationMonitor, FedProx):
    """FedProx natif avec compteurs de communication D4."""
