"""Lancement, contrôle et reprise des campagnes Flower D4."""

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from d4.config import Settings, load_project_config
from d4.metrics import load_metrics_json
from d4.storage.atomic import atomic_write_text
from d4.storage.paths import resolve_user_path


PROJECT_DIR = Path(__file__).resolve().parent
SUPERLINK = "local-deployment"
MANIFEST_VERSION = "1.0"
PROCESS_TIMEOUT_DEFAULT = 3600
REMOTE_STATE_TIMEOUT = 30
REMOTE_RUN_LIST_LIMIT = 1000
logger = logging.getLogger("d4.experiments")


class RemoteRunStateUncertainError(RuntimeError):
    """Un run Flower peut encore être actif sur le SuperLink."""

    def __init__(self, message: str, *, failure_kind: str = "remote-state-uncertain") -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


EXPERIMENTS = [
    {"name": "E01_fedavg_iid", "strategy": "fedavg", "non-iid": False, "simulate-dropout": False},
    {
        "name": "E02_fedavg_non_iid",
        "strategy": "fedavg",
        "non-iid": True,
        "simulate-dropout": False,
    },
    {"name": "E03_fedprox_iid", "strategy": "fedprox", "non-iid": False, "simulate-dropout": False},
    {
        "name": "E04_fedprox_non_iid",
        "strategy": "fedprox",
        "non-iid": True,
        "simulate-dropout": False,
    },
    {"name": "E05_fedavg_dropout", "strategy": "fedavg", "non-iid": True, "simulate-dropout": True},
    {
        "name": "E06_fedprox_dropout",
        "strategy": "fedprox",
        "non-iid": True,
        "simulate-dropout": True,
    },
]

CAMPAIGN_OVERRIDES = {
    "fraction-train": 1.0,
    "fraction-evaluate": 0.0,
    "centralized-evaluation": True,
    "communication-monitoring": True,
    "export-metrics": True,
    "save-global-model": True,
}


def _flower_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        if "'" not in value and "\n" not in value and "\r" not in value:
            return f"'{value}'"
        if '"' not in value:
            return json.dumps(value, ensure_ascii=False)
        raise ValueError(
            "La syntaxe Flower --run-config ne peut pas échapper les deux types "
            "de guillemets; utilisez le fichier TOML de configuration."
        )
    if value is None or isinstance(value, (int, float)):
        return str(value)
    raise TypeError(f"Valeur de configuration Flower non prise en charge: {type(value).__name__}")


def build_run_config(config: dict[str, object]) -> str:
    """Construit une chaîne d'overrides vérifiable par le parseur Flower."""

    return " ".join(f"{key}={_flower_value(value)}" for key, value in config.items())


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    raise TypeError(f"Valeur TOML non prise en charge: {type(value).__name__}")


def write_run_config(path: Path, config: dict[str, object]) -> None:
    """Écrit les overrides dans un TOML, robuste aux espaces et guillemets."""

    content = "\n".join(f"{key} = {_toml_value(value)}" for key, value in config.items()) + "\n"
    atomic_write_text(path, lambda stream: stream.write(content), encoding="utf-8")


def _flower_executable() -> str:
    executable = shutil.which("flwr")
    if executable:
        return executable
    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path(sys.executable).with_name(f"flwr{suffix}")
    if candidate.exists():
        return str(candidate)
    raise RuntimeError("Flower est introuvable dans l'environnement Python actif.")


def _validate_result(
    result: dict,
    experiment: dict,
    config: dict[str, object],
    clients: int,
    dropout_client: int,
) -> None:
    rounds = config["num-server-rounds"]
    if result.get("status", "completed") != "completed":
        raise RuntimeError(f"Flower a terminé avec le statut {result.get('status')!r}.")
    if result.get("completed-rounds") != rounds:
        raise RuntimeError(
            f"Run incomplet: {result.get('completed-rounds')} agrégations réussies sur {rounds}."
        )
    metrics = {row.get("round"): row for row in result.get("rounds", [])}
    for round_id in range(1, rounds + 1):
        row = metrics.get(round_id)
        if row is None:
            raise RuntimeError(f"Métriques absentes au round {round_id}.")
        expected_successes = clients
        if experiment["simulate-dropout"] and round_id == config["dropout-round"]:
            if not 0 <= dropout_client < clients:
                raise RuntimeError("Le partition-id de défaillance est hors plage.")
            expected_successes -= 1
        if row.get("selected-clients") != clients:
            raise RuntimeError(
                f"Round {round_id}: {row.get('selected-clients')} partitions sélectionnées, "
                f"{clients} attendues. Vérifie les clients Flower disponibles."
            )
        if row.get("successful-clients") != expected_successes:
            raise RuntimeError(
                f"Round {round_id}: {row.get('successful-clients')} contributions agrégées, "
                f"{expected_successes} attendues."
            )
        diagnostics = next(
            (item for item in result.get("round-diagnostics", []) if item.get("round") == round_id),
            {},
        )
        if diagnostics.get("aggregation-succeeded") is not True:
            raise RuntimeError(f"Flower n'a pas confirmé l'agrégation du round {round_id}.")
        expected_errors = 1 if expected_successes < clients else 0
        if diagnostics.get("error-replies") != expected_errors:
            raise RuntimeError(f"Round {round_id}: nombre de réponses d'erreur inattendu.")
        if diagnostics.get("missing-replies") != 0:
            raise RuntimeError(f"Round {round_id}: une réponse client manque.")
        if diagnostics.get("model-reply-clients") != expected_successes:
            raise RuntimeError(f"Round {round_id}: nombre de réponses avec modèle inattendu.")
        if diagnostics.get("received-replies") != clients:
            raise RuntimeError(f"Round {round_id}: nombre total de réponses inattendu.")
        if diagnostics.get("accepted-contributions") != expected_successes:
            raise RuntimeError(f"Round {round_id}: nombre de contributions acceptées inattendu.")
        if expected_errors:
            reasons = diagnostics.get("error-details", [])
            expected_identity = f"partition-id={dropout_client}"
            expected_round = f"server-round={round_id}"
            if not any(
                expected_identity in reason and expected_round in reason for reason in reasons
            ):
                raise RuntimeError(
                    f"Round {round_id}: la défaillance simulée n'est pas attribuée à la partition attendue."
                )


def run_experiment(
    experiment: dict,
    campaign_id: str,
    common_config: dict[str, object],
    *,
    clients: int,
    dropout_client: int,
    attempt_dir: Path,
    process_timeout: float,
) -> tuple[dict, Path]:
    """Lance un scénario isolé, puis valide les métriques exportées par le serveur."""

    config = {
        **common_config,
        "strategy": experiment["strategy"],
        "non-iid": experiment["non-iid"],
        "simulate-dropout": experiment["simulate-dropout"],
        "dropout-client": dropout_client,
    }
    output_dir = attempt_dir / "results"
    config["results-dir"] = str(output_dir)
    Settings.from_config(config)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = attempt_dir / "flower-run-config.toml"
    write_run_config(run_config_path, config)
    command = [
        _flower_executable(),
        "run",
        ".",
        SUPERLINK,
        "--stream",
        "--run-config",
        str(run_config_path),
    ]
    logger.info(
        "Lancement %s (%s clients, timeout %.0fs).", experiment["name"], clients, process_timeout
    )
    try:
        subprocess.run(
            command,
            cwd=PROJECT_DIR,
            check=True,
            timeout=process_timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise RemoteRunStateUncertainError(
            f"Timeout local après {process_timeout:g}s; un run Flower distant peut encore être actif "
            "et son état doit être vérifié séparément.",
            failure_kind="process-timeout",
        ) from error
    except subprocess.CalledProcessError as error:
        raise RemoteRunStateUncertainError(
            "La CLI Flower a échoué après un éventuel envoi; l'état distant doit être vérifié.",
            failure_kind="remote-state-uncertain",
        ) from error
    except OSError as error:
        raise RuntimeError(f"Impossible de lancer Flower: {error}") from error

    json_files = list(output_dir.rglob("metrics.json")) if output_dir.exists() else []
    if len(json_files) != 1:
        raise RuntimeError(f"Export JSON absent ou ambigu pour {experiment['name']}.")
    result = load_metrics_json(json_files[0])
    _validate_result(result, experiment, config, clients, dropout_client)
    return result, json_files[0]


def extract_summary(experiment: dict, result: dict) -> dict:
    rows = result["rounds"]
    final_round = max((row for row in rows if row["round"] > 0), key=lambda row: row["round"])
    initial_round = next(row for row in rows if row["round"] == 0)
    return {
        "experiment": experiment["name"],
        "run-id": result["run-id"],
        "strategy": experiment["strategy"],
        "non-iid": experiment["non-iid"],
        "simulate-dropout": experiment["simulate-dropout"],
        "completed-rounds": result["completed-rounds"],
        "initial-accuracy": initial_round["global-accuracy"],
        "final-accuracy": final_round["global-accuracy"],
        "final-loss": final_round["global-loss"],
        "accuracy-gain-pp": round(
            (final_round["global-accuracy"] - initial_round["global-accuracy"]) * 100,
            4,
        ),
        "total-bytes": final_round["cumulative-bytes"],
        "total-duration": sum(row["round-duration"] or 0 for row in rows),
        "total-failures": sum(row["failed-clients"] or 0 for row in rows if row["round"] > 0),
        "checkpoint-path": result.get("checkpoint-path"),
    }


def save_summary(summaries: list[dict], campaign_dir: Path) -> Path:
    filepath = campaign_dir / "summary.csv"
    if not summaries:
        return filepath

    def writer(stream):
        output = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        output.writeheader()
        output.writerows(summaries)

    atomic_write_text(filepath, writer, encoding="utf-8-sig", newline="")
    return filepath


def _write_manifest(path: Path, manifest: dict) -> None:
    atomic_write_text(
        path,
        lambda stream: (
            json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False),
            stream.write("\n"),
        ),
        encoding="utf-8",
    )


def _load_manifest(path: Path) -> tuple[Path, dict]:
    manifest_path = path / "manifest.json" if path.is_dir() else path
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("schema-version") != MANIFEST_VERSION:
        raise ValueError("Manifeste de campagne absent ou version inconnue.")
    if not isinstance(manifest.get("scenarios"), dict):
        raise ValueError("Le manifeste ne contient pas de scénarios valides.")
    order = manifest.get("scenario-order")
    if not isinstance(order, list) or set(order) != set(manifest["scenarios"]):
        raise ValueError("L'ordre des scénarios ne correspond pas au manifeste.")
    valid_names = {item["name"] for item in EXPERIMENTS}
    if not set(order) <= valid_names:
        raise ValueError("Le manifeste contient un scénario inconnu.")
    valid_statuses = {"pending", "running", "completed", "failed", "interrupted"}
    for name, entry in manifest["scenarios"].items():
        if (
            not isinstance(entry, dict)
            or entry.get("status") not in valid_statuses
            or not isinstance(entry.get("attempts"), list)
        ):
            raise ValueError(f"Entrée de scénario invalide dans le manifeste: {name}.")
        if entry["status"] == "completed" and not isinstance(entry.get("summary"), dict):
            raise ValueError(f"Résumé absent pour le scénario terminé: {name}.")
    if "remote-state-uncertain" in manifest and not isinstance(
        manifest["remote-state-uncertain"], bool
    ):
        raise ValueError("Le champ remote-state-uncertain doit être booléen.")
    return manifest_path, manifest


def _failure_kind(error: BaseException) -> str | None:
    """Repère un timeout même s'il est enveloppé par une exception métier."""

    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, RemoteRunStateUncertainError):
            return current.failure_kind
        if isinstance(current, subprocess.TimeoutExpired):
            return "process-timeout"
        current = current.__cause__ or current.__context__
    return None


def _manifest_needs_remote_check(manifest: dict) -> bool:
    """Les statuts locaux running/interrupted ne prouvent pas l'arrêt distant."""

    if manifest.get("remote-state-uncertain") is True or manifest.get("status") in {
        "running",
        "interrupted",
    }:
        return True
    for entry in manifest["scenarios"].values():
        if entry["status"] in {"running", "interrupted"} or (
            entry.get("remote-state-uncertain") is True and not entry.get("remote-state-resolution")
        ):
            return True
        for attempt in entry["attempts"]:
            unresolved = attempt.get("remote-state-uncertain") is True and not attempt.get(
                "remote-state-resolution"
            )
            if attempt.get("status") in {"running", "interrupted"} or unresolved:
                return True
    return False


def _verify_remote_idle() -> dict:
    """Autorise une reprise uniquement après une liste Flower accessible et inactive."""

    command = [
        _flower_executable(),
        "list",
        SUPERLINK,
        "--limit",
        str(REMOTE_RUN_LIST_LIMIT),
        "--format",
        "json",
    ]
    try:
        response = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            check=True,
            capture_output=True,
            text=True,
            timeout=REMOTE_STATE_TIMEOUT,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RemoteRunStateUncertainError(
            f"Impossible de confirmer l'état du SuperLink ({type(error).__name__}); reprise bloquée."
        ) from error

    try:
        payload = json.loads(response.stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise RemoteRunStateUncertainError(
            "La réponse de flwr list est illisible; reprise bloquée."
        ) from error
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise RemoteRunStateUncertainError(
            "Flower n'a pas confirmé la liste des runs; reprise bloquée."
        )
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise RemoteRunStateUncertainError(
            "La réponse de flwr list ne contient pas une liste de runs; reprise bloquée."
        )
    if len(runs) >= REMOTE_RUN_LIST_LIMIT:
        raise RemoteRunStateUncertainError(
            "La liste Flower peut être tronquée; reprise bloquée par sécurité."
        )
    active_runs = [
        run
        for run in runs
        if not isinstance(run, dict) or not str(run.get("status", "")).startswith("finished:")
    ]
    if active_runs:
        details = [
            f"{run.get('run-id', '?')} ({run.get('status', 'statut inconnu')})"
            if isinstance(run, dict)
            else "run illisible"
            for run in active_runs
        ]
        raise RemoteRunStateUncertainError(
            "Run(s) Flower encore actif(s): " + ", ".join(details) + ". Reprise bloquée."
        )
    return {
        "verified-at": datetime.now(timezone.utc).isoformat(),
        "method": "flwr list --format json",
        "active-runs": 0,
    }


def _record_attempt_failure(manifest: dict, entry: dict, attempt: dict, error: Exception) -> bool:
    """Enregistre l'échec et retourne True si l'état distant reste incertain."""

    failure_kind = _failure_kind(error)
    message = str(error)
    attempt.update(
        {
            "status": "failed",
            "finished-at": datetime.now(timezone.utc).isoformat(),
            "error": message,
            "failure-kind": failure_kind or "experiment-error",
            "remote-state-uncertain": failure_kind is not None,
        }
    )
    attempt.setdefault("run-id", None)
    entry["status"] = "failed"
    entry["error"] = message
    entry["failure-kind"] = failure_kind or "experiment-error"
    entry["remote-state-uncertain"] = failure_kind is not None
    if failure_kind is not None:
        manifest["remote-state-uncertain"] = True
        manifest["failure-kind"] = failure_kind
        manifest["error"] = message
    return failure_kind is not None


def _uncertain_failure_message(failure_kind: str | None) -> str:
    if failure_kind == "process-timeout":
        return (
            "Timeout local détecté. Le run Flower distant peut encore être actif. "
            "La campagne a été suspendue; vérifiez son état avant toute reprise. "
            "Aucun nouveau scénario ne sera lancé."
        )
    return (
        "La CLI Flower a échoué après un éventuel envoi. L'état distant reste incertain. "
        "La campagne a été suspendue; vérifiez le SuperLink avant toute reprise. "
        "Aucun nouveau scénario ne sera lancé."
    )


def _persist_manifest_after_error(path: Path, manifest: dict) -> bool:
    """Tente d'enregistrer l'état sans masquer l'erreur qui a déclenché le traitement."""

    try:
        _write_manifest(path, manifest)
    except Exception:
        logger.exception(
            "Impossible de persister le manifeste; l'erreur initiale reste prioritaire."
        )
        return False
    return True


def _mark_campaign_interrupted(manifest: dict) -> None:
    """Conserve l'historique et signale toute tentative laissée en cours."""

    remote_uncertain = False
    for entry in manifest["scenarios"].values():
        if entry["status"] == "running":
            entry["status"] = "interrupted"
            entry["remote-state-uncertain"] = True
            remote_uncertain = True
        for attempt in entry["attempts"]:
            if attempt["status"] == "running":
                attempt.update(
                    {
                        "status": "interrupted",
                        "finished-at": datetime.now(timezone.utc).isoformat(),
                        "failure-kind": "user-interrupt",
                        "remote-state-uncertain": True,
                    }
                )
                attempt.setdefault("run-id", None)
                remote_uncertain = True
    manifest["status"] = "interrupted"
    manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
    if remote_uncertain:
        manifest["remote-state-uncertain"] = True
        manifest["failure-kind"] = "user-interrupt"


def _new_campaign(defaults: dict, args) -> tuple[Path, dict]:
    clients = args.clients if args.clients is not None else 2
    rounds = args.rounds if args.rounds is not None else defaults["num-server-rounds"]
    dropout_client = (
        args.dropout_client if args.dropout_client is not None else defaults["dropout-client"]
    )
    timeout = args.process_timeout if args.process_timeout is not None else PROCESS_TIMEOUT_DEFAULT
    if clients <= 0:
        raise ValueError("--clients doit être supérieur à zéro.")
    if not 0 <= dropout_client < clients:
        raise ValueError(
            "--dropout-client doit référencer une partition comprise dans [0, clients[."
        )
    if timeout <= 0:
        raise ValueError("--process-timeout doit être strictement positif.")
    if not math.isfinite(timeout):
        raise ValueError("--process-timeout doit être une durée finie.")
    chosen = [EXPERIMENTS[1], EXPERIMENTS[3]] if args.quick else EXPERIMENTS
    if args.quick and rounds <= 0:
        raise ValueError("--rounds doit être supérieur à zéro.")
    if any(item["simulate-dropout"] for item in chosen) and rounds < defaults["dropout-round"]:
        raise ValueError("La campagne complète doit inclure le round de défaillance configuré.")
    base_config = {
        **defaults,
        **CAMPAIGN_OVERRIDES,
        "num-server-rounds": rounds,
        "min-train-nodes": clients,
        "min-available-nodes": clients,
        "dropout-client": dropout_client,
    }
    Settings.from_config(base_config)
    results_root = resolve_user_path(base_config["results-dir"])
    campaign_id = f"campaign_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    campaign_dir = results_root / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema-version": MANIFEST_VERSION,
        "campaign-id": campaign_id,
        "status": "pending",
        "remote-state-uncertain": False,
        "created-at": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "clients": clients,
            "rounds": rounds,
            "dropout-client": dropout_client,
            "process-timeout": timeout,
            "quick": bool(args.quick),
            "common-config": base_config,
        },
        "scenario-order": [item["name"] for item in chosen],
        "scenarios": {
            item["name"]: {"status": "pending", "attempts": [], "summary": None} for item in chosen
        },
    }
    return campaign_dir, manifest


def _resume_settings(manifest: dict, args) -> tuple[int, int, int, float, bool, dict]:
    parameters = manifest["parameters"]
    expected = {
        "clients": args.clients,
        "rounds": args.rounds,
        "dropout-client": args.dropout_client,
        "process-timeout": args.process_timeout,
    }
    for key, requested in expected.items():
        if requested is not None and requested != parameters[key]:
            raise ValueError(
                f"La reprise conserve {key}={parameters[key]!r}; la valeur fournie diffère."
            )
    if args.quick is not None and args.quick != parameters["quick"]:
        raise ValueError("Le choix --quick de la reprise doit correspondre au manifeste.")
    return (
        parameters["clients"],
        parameters["rounds"],
        parameters["dropout-client"],
        parameters["process-timeout"],
        parameters["quick"],
        parameters["common-config"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lance ou reprend une campagne d'expériences Flower D4."
    )
    parser.add_argument("--rounds", type=int)
    parser.add_argument(
        "--clients", type=int, help="Nombre de partitions Flower attendues (défaut: 2)."
    )
    parser.add_argument(
        "--dropout-client", type=int, help="partition-id en défaut (défaut: configuration Flower)."
    )
    parser.add_argument(
        "--process-timeout",
        type=float,
        help="Timeout du processus Flower en secondes (séparé de round-timeout).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=None,
        help="Exécute uniquement les deux scénarios rapides E02/E04.",
    )
    parser.add_argument(
        "--resume", type=Path, help="Reprend une campagne depuis son dossier ou manifest.json."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    defaults = load_project_config(PROJECT_DIR / "pyproject.toml")

    if args.resume:
        manifest_path, manifest = _load_manifest(args.resume.expanduser())
        campaign_dir = manifest_path.parent
        clients, rounds, dropout_client, process_timeout, quick, common_config = _resume_settings(
            manifest, args
        )
        Settings.from_config(common_config)
        if (
            common_config["min-train-nodes"] != clients
            or common_config["min-available-nodes"] != clients
        ):
            raise ValueError("Le manifeste ne respecte pas le nombre de clients déclaré.")
        remote_verification = None
        if _manifest_needs_remote_check(manifest):
            try:
                remote_verification = _verify_remote_idle()
            except RemoteRunStateUncertainError as error:
                manifest["remote-state-uncertain"] = True
                manifest.setdefault("failure-kind", "remote-state-uncertain")
                manifest["remote-state-check-error"] = str(error)
                _persist_manifest_after_error(manifest_path, manifest)
                logger.error(
                    "Reprise suspendue. Vérifiez l'état distant avec `flwr list %s`. "
                    "Aucun nouveau scénario n'a été lancé ni arrêté: %s",
                    SUPERLINK,
                    error,
                )
                return 1
            manifest["remote-state-uncertain"] = False
            manifest.pop("failure-kind", None)
            manifest.pop("error", None)
            manifest.pop("remote-state-check-error", None)
            manifest["remote-state-verified-at"] = remote_verification["verified-at"]
            manifest["remote-state-verification"] = remote_verification["method"]
            for entry in manifest["scenarios"].values():
                if entry.get("remote-state-uncertain") is True:
                    entry["remote-state-uncertain"] = False
                    entry["remote-state-resolution"] = remote_verification
                for attempt in entry["attempts"]:
                    if attempt.get("remote-state-uncertain") is True:
                        attempt["remote-state-resolution"] = remote_verification
        for entry in manifest["scenarios"].values():
            if entry["status"] in {"running", "interrupted"}:
                entry["status"] = "failed"
                entry["error"] = (
                    "Processus précédent interrompu avant l'état final; nouvel essai créé."
                )
            for attempt in entry["attempts"]:
                if attempt["status"] == "running":
                    attempt.update(
                        {
                            "status": "interrupted",
                            "finished-at": datetime.now(timezone.utc).isoformat(),
                            "error": "Tentative locale interrompue; état distant vérifié séparément.",
                        }
                    )
    else:
        campaign_dir, manifest = _new_campaign(defaults, args)
        manifest_path = campaign_dir / "manifest.json"
        parameters = manifest["parameters"]
        clients = parameters["clients"]
        dropout_client = parameters["dropout-client"]
        process_timeout = parameters["process-timeout"]
        common_config = parameters["common-config"]

    _write_manifest(manifest_path, manifest)
    manifest["status"] = "running"
    summaries = [
        manifest["scenarios"][name]["summary"]
        for name in manifest["scenario-order"]
        if manifest["scenarios"][name].get("status") == "completed"
        and manifest["scenarios"][name].get("summary") is not None
    ]
    active_attempt = None
    active_entry = None
    try:
        for experiment_name in manifest["scenario-order"]:
            entry = manifest["scenarios"][experiment_name]
            if entry["status"] == "completed":
                continue
            experiment = next(item for item in EXPERIMENTS if item["name"] == experiment_name)
            attempt_number = len(entry["attempts"]) + 1
            active_attempt = (
                campaign_dir / "attempts" / experiment_name / f"attempt_{attempt_number:03d}"
            )
            active_entry = entry
            active_attempt.mkdir(parents=True, exist_ok=False)
            attempt = {
                "attempt": attempt_number,
                "status": "running",
                "started-at": datetime.now(timezone.utc).isoformat(),
                "directory": str(active_attempt.relative_to(campaign_dir)),
            }
            entry["attempts"].append(attempt)
            entry["status"] = "running"
            entry.pop("error", None)
            _write_manifest(manifest_path, manifest)
            result, result_path = run_experiment(
                experiment,
                manifest["campaign-id"],
                common_config,
                clients=clients,
                dropout_client=dropout_client,
                attempt_dir=active_attempt,
                process_timeout=process_timeout,
            )
            summary = extract_summary(experiment, result)
            attempt.update(
                {
                    "status": "completed",
                    "finished-at": datetime.now(timezone.utc).isoformat(),
                    "result-json": str(result_path.relative_to(campaign_dir)),
                    "run-id": result["run-id"],
                }
            )
            entry["status"] = "completed"
            entry["summary"] = summary
            entry.pop("error", None)
            entry.pop("failure-kind", None)
            entry["remote-state-uncertain"] = False
            summaries = [
                manifest["scenarios"][name]["summary"]
                for name in manifest["scenario-order"]
                if manifest["scenarios"][name].get("status") == "completed"
                and manifest["scenarios"][name].get("summary") is not None
            ]
            save_summary(summaries, campaign_dir)
            _write_manifest(manifest_path, manifest)
            logger.info("Scénario %s terminé.", experiment_name)
            active_attempt = None
            active_entry = None
    except KeyboardInterrupt:
        _mark_campaign_interrupted(manifest)
        _persist_manifest_after_error(manifest_path, manifest)
        logger.warning(
            "Campagne interrompue localement. Un run distant peut rester actif; "
            "vérifiez `flwr list %s` avant toute reprise.",
            SUPERLINK,
        )
        return 130
    except Exception as error:
        if active_entry and active_entry["attempts"]:
            remote_uncertain = _record_attempt_failure(
                manifest, active_entry, active_entry["attempts"][-1], error
            )
            if remote_uncertain:
                manifest["status"] = "failed"
                manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
                persisted = _persist_manifest_after_error(manifest_path, manifest)
                logger.error(
                    "%s%s",
                    _uncertain_failure_message(active_entry["attempts"][-1].get("failure-kind")),
                    "" if persisted else " Le manifeste n'a pas pu être enregistré.",
                )
                return 1
            if not _persist_manifest_after_error(manifest_path, manifest):
                logger.error(
                    "Campagne arrêtée: l'échec n'a pas pu être enregistré dans le manifeste."
                )
                return 1
            logger.exception("Scénario en échec: %s", active_entry)
            active_attempt = None
            active_entry = None
            # Continue with the next scenario; successful attempts stay preserved.
            try:
                return _continue_after_failure(
                    manifest_path,
                    manifest,
                    campaign_dir,
                    defaults,
                    args,
                    start_after=experiment_name,
                )
            except KeyboardInterrupt:
                _mark_campaign_interrupted(manifest)
                _persist_manifest_after_error(manifest_path, manifest)
                logger.warning(
                    "Campagne interrompue pendant la poursuite. Vérifiez `flwr list %s` "
                    "avant toute reprise.",
                    SUPERLINK,
                )
                return 130
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
        _persist_manifest_after_error(manifest_path, manifest)
        logger.exception("Campagne interrompue avant le lancement d'un scénario.")
        return 1

    unfinished = any(value["status"] != "completed" for value in manifest["scenarios"].values())
    manifest["status"] = "failed" if unfinished else "completed"
    manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)
    save_summary(summaries, campaign_dir)
    logger.info(
        "Campagne %s: %s. Manifeste: %s", manifest["campaign-id"], manifest["status"], manifest_path
    )
    return 1 if unfinished else 0


def _continue_after_failure(manifest_path, manifest, campaign_dir, defaults, args, start_after):
    """Relance les scénarios suivants sans effacer la tentative en échec."""

    manifest["status"] = "running"
    _write_manifest(manifest_path, manifest)
    order = manifest["scenario-order"]
    start_index = order.index(start_after) + 1
    clients = manifest["parameters"]["clients"]
    dropout_client = manifest["parameters"]["dropout-client"]
    timeout = manifest["parameters"]["process-timeout"]
    common_config = manifest["parameters"]["common-config"]
    for name in order[start_index:]:
        entry = manifest["scenarios"][name]
        if entry["status"] == "completed":
            continue
        experiment = next(item for item in EXPERIMENTS if item["name"] == name)
        attempt_number = len(entry["attempts"]) + 1
        attempt_dir = campaign_dir / "attempts" / name / f"attempt_{attempt_number:03d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        attempt = {
            "attempt": attempt_number,
            "status": "running",
            "started-at": datetime.now(timezone.utc).isoformat(),
            "directory": str(attempt_dir.relative_to(campaign_dir)),
        }
        entry["attempts"].append(attempt)
        entry["status"] = "running"
        _write_manifest(manifest_path, manifest)
        try:
            result, result_path = run_experiment(
                experiment,
                manifest["campaign-id"],
                common_config,
                clients=clients,
                dropout_client=dropout_client,
                attempt_dir=attempt_dir,
                process_timeout=timeout,
            )
            summary = extract_summary(experiment, result)
            attempt.update(
                {
                    "status": "completed",
                    "finished-at": datetime.now(timezone.utc).isoformat(),
                    "result-json": str(result_path.relative_to(campaign_dir)),
                    "run-id": result["run-id"],
                }
            )
            entry["status"] = "completed"
            entry["summary"] = summary
            entry.pop("error", None)
        except KeyboardInterrupt:
            _mark_campaign_interrupted(manifest)
            _persist_manifest_after_error(manifest_path, manifest)
            logger.warning(
                "Campagne interrompue localement. Un run distant peut rester actif; "
                "vérifiez `flwr list %s` avant toute reprise.",
                SUPERLINK,
            )
            return 130
        except Exception as error:
            remote_uncertain = _record_attempt_failure(manifest, entry, attempt, error)
            if remote_uncertain:
                manifest["status"] = "failed"
                manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
                persisted = _persist_manifest_after_error(manifest_path, manifest)
                logger.error(
                    "%s%s",
                    _uncertain_failure_message(attempt.get("failure-kind")),
                    "" if persisted else " Le manifeste n'a pas pu être enregistré.",
                )
                return 1
            logger.exception("Scénario en échec: %s", name)
        summaries = [
            manifest["scenarios"][item]["summary"]
            for item in order
            if manifest["scenarios"][item].get("status") == "completed"
            and manifest["scenarios"][item].get("summary") is not None
        ]
        save_summary(summaries, campaign_dir)
        _write_manifest(manifest_path, manifest)
    unfinished = any(value["status"] != "completed" for value in manifest["scenarios"].values())
    manifest["status"] = "failed" if unfinished else "completed"
    manifest["finished-at"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)
    return 1 if unfinished else 0


if __name__ == "__main__":
    raise SystemExit(main())
