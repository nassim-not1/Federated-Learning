"""Schéma de métriques commun au CSV et à l'enveloppe JSON D4."""

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping

from d4.storage.atomic import atomic_write, atomic_write_text
from d4.storage.paths import resolve_user_path


CSV_FIELDS = [
    "run-id",
    "strategy",
    "non-iid",
    "round",
    "train-accuracy",
    "train-loss",
    "eval-accuracy",
    "eval-loss",
    "global-accuracy",
    "global-loss",
    "global-num-examples",
    "train-download-bytes",
    "train-upload-bytes",
    "eval-download-bytes",
    "eval-upload-bytes",
    "download-bytes",
    "upload-bytes",
    "total-bytes",
    "cumulative-bytes",
    "round-duration",
    "selected-clients",
    "successful-clients",
    "failed-clients",
]
JSON_SCHEMA_VERSION = "1.0"
_DIAGNOSTIC_FIELDS = {
    "model-reply-clients",
    "received-replies",
    "accepted-contributions",
    "error-replies",
    "missing-replies",
    "error-details",
    "aggregation-succeeded",
    "aggregation-error",
    "communication-measurement",
}


@dataclass(frozen=True)
class RoundMetrics:
    """Représentation stable d'une ligne du schéma CSV historique à 23 colonnes."""

    run_id: str
    strategy: str
    non_iid: bool
    round: int
    values: Mapping[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        row = dict.fromkeys(CSV_FIELDS)
        row.update(
            {
                "run-id": self.run_id,
                "strategy": self.strategy,
                "non-iid": self.non_iid,
                "round": self.round,
            }
        )
        unknown = set(self.values) - set(CSV_FIELDS)
        if unknown:
            raise ValueError(f"Champs de métriques inconnus : {sorted(unknown)}")
        row.update(self.values)
        return row


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    return value


def collect_metrics(result, config, run_id, communication_history, completed_rounds):
    """Fusionne les historiques Flower et de communication dans le CSV v1."""

    result = result or object()
    train_history = getattr(result, "train_metrics_clientapp", {}) or {}
    eval_history = getattr(result, "evaluate_metrics_clientapp", {}) or {}
    global_history = getattr(result, "evaluate_metrics_serverapp", {}) or {}
    network_by_round = {row["round"]: row for row in communication_history}
    rounds = sorted(
        set(completed_rounds)
        | set(train_history)
        | set(eval_history)
        | set(global_history)
        | set(network_by_round)
    )
    rows = []
    for server_round in rounds:
        fields = {}
        for source, keys in (
            (train_history.get(server_round, {}), ("train-accuracy", "train-loss")),
            (eval_history.get(server_round, {}), ("eval-accuracy", "eval-loss")),
            (
                global_history.get(server_round, {}),
                ("global-accuracy", "global-loss", "num-examples"),
            ),
            (network_by_round.get(server_round, {}), tuple(CSV_FIELDS[11:])),
        ):
            for key in keys:
                target = "global-num-examples" if key == "num-examples" else key
                fields[target] = source.get(key)
        rows.append(
            RoundMetrics(
                run_id=str(run_id),
                strategy=str(config.get("strategy", "unknown")),
                non_iid=bool(config.get("non-iid", False)),
                round=server_round,
                values=_finite_or_none(fields),
            ).to_row()
        )
    return rows


def _reject_constant(value: str):
    raise ValueError(f"Constante JSON non standard interdite : {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Clé JSON dupliquée : {key}")
        result[key] = value
    return result


def load_metrics_json(path: str | Path) -> dict[str, Any]:
    """Lit un export v1 ou un ancien export non versionné."""

    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(
            stream,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    if not isinstance(payload, dict):
        raise ValueError("L'export de métriques doit être un objet JSON.")
    version = payload.get("schema-version")
    if version is not None and version != JSON_SCHEMA_VERSION:
        raise ValueError(f"Version d'export non prise en charge : {version!r}.")
    if not isinstance(payload.get("rounds", []), list):
        raise ValueError("Le champ rounds doit être une liste.")
    return payload


def export_metrics(
    result,
    config,
    run_id,
    communication_history,
    completed_rounds,
    checkpoint_path=None,
    *,
    status: str = "completed",
    error: str | None = None,
):
    """Écrit le CSV historique et l'enveloppe JSON versionnée, chacun atomiquement."""

    if status not in {"running", "completed", "failed", "interrupted"}:
        raise ValueError(f"Statut de run invalide : {status!r}.")
    directory = resolve_user_path(config["results-dir"])
    run_directory = directory / f"{config.get('strategy', 'unknown')}_{run_id}"
    run_directory.mkdir(parents=True, exist_ok=True)
    rows = collect_metrics(result, config, run_id, communication_history, completed_rounds)
    csv_path = run_directory / "metrics.csv"

    def write_csv(stream):
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write_text(csv_path, write_csv, encoding="utf-8-sig", newline="")

    payload = _finite_or_none(
        {
            "schema-version": JSON_SCHEMA_VERSION,
            "run-id": str(run_id),
            "exported-at": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "error": error,
            "config": dict(config),
            "completed-rounds": len(completed_rounds),
            "completed-round-ids": sorted(completed_rounds),
            "attempted-rounds": sorted({row["round"] for row in rows if row["round"] > 0}),
            "communication-measurement": "Logical Flower ArrayRecord bytes; excludes protocol and transport overhead.",
            "evaluation-upload-note": "Zero means no ArrayRecord weights were returned; Flower metrics and protocol traffic may still be present.",
            "checkpoint-path": str(checkpoint_path) if checkpoint_path is not None else None,
            "round-diagnostics": [
                {
                    "round": item.get("round"),
                    **{key: item.get(key) for key in _DIAGNOSTIC_FIELDS if key in item},
                }
                for item in communication_history
            ],
            "rounds": rows,
        }
    )
    json_path = run_directory / "metrics.json"

    def write_json(stream):
        import io

        text_stream = io.TextIOWrapper(stream, encoding="utf-8")
        try:
            json.dump(payload, text_stream, indent=2, ensure_ascii=False, allow_nan=False)
            text_stream.write("\n")
            text_stream.flush()
        finally:
            text_stream.detach()

    atomic_write(json_path, write_json)
    return csv_path, json_path
