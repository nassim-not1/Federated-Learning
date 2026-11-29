 #!/usr/bin/env python3
"""Validation D4 avant Opacus — Python 3.11, commit de référence d3b6581.
À placer à la racine du dépôt. Aucun commit, push ou changement de pyproject.
Par défaut: tests locaux + campagne réelle avec SuperLink/SuperNodes déjà actifs.
Utiliser --local-only pour les tests sans infrastructure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
REFERENCE = "d3b658141d953b68c25a7475c4a81f33928edb7f"
PROFILE = "local-deployment"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def finite(value, label, minimum=0, maximum=math.inf):
    require(type(value) in (float, int) and math.isfinite(value), f"{label}: nombre invalide {value!r}")
    require(minimum <= value <= maximum, f"{label}: hors bornes {value!r}")
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Validator:
    def __init__(self, args):
        self.args = args
        self.output = (args.output or Path.home() / "d4-results" / "validation") / (
            datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        )
        self.output = self.output.expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.report = {"reference-commit": REFERENCE, "started-at": datetime.now(timezone.utc).isoformat(),
                       "python": sys.version, "mode": "local" if args.local_only else "distributed",
                       "checks": [], "not-implemented": ["UCI HAR", "Opacus", "epsilon/delta", "MQTT", "Docker/Grafana"]}
        self.flwr = None
        self.block_remote = False

    def save(self):
        dest = self.output / "rapport_validation.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp, dest)

    def check(self, name, fn):
        print(f"\n=== {name} ===", flush=True)
        start = time.monotonic()
        try:
            details = fn()
            status = "PASS"
        except Exception as exc:
            details = f"{type(exc).__name__}: {exc}"
            status = "FAIL"
        except KeyboardInterrupt:
            self.record(name, "INTERRUPTED", "Interruption utilisateur", start)
            raise
        self.record(name, status, details, start)
        return status == "PASS"

    def record(self, name, status, details=None, start=None):
        item = {"test": name, "status": status, "details": details}
        if start is not None:
            item["seconds"] = round(time.monotonic() - start, 2)
        self.report["checks"].append(item)
        self.save()
        print(f"[{status}] {name}: {details}", flush=True)

    def command(self, name, cmd, timeout=180, json_output=False):
        """Exécution sans shell; stdout/stderr conservés, délai borné."""
        log = self.output / f"{name}.log"
        print("Commande:", subprocess.list2cmdline([str(c) for c in cmd]), flush=True)
        try:
            p = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            log.write_text(str(exc.stdout or "") + "\n" + str(exc.stderr or ""), encoding="utf-8")
            raise RuntimeError(f"Timeout local ({timeout}s); voir {log}") from exc
        log.write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr, encoding="utf-8")
        require(p.returncode == 0, f"code {p.returncode}; voir {log}")
        if json_output:
            payload = json.loads(p.stdout)
            require(isinstance(payload, dict) and payload.get("success") is True, f"CLI Flower: {payload}")
            return payload
        return p.stdout.strip()

    def prepare(self):
        require(sys.version_info >= (3, 11), "Python 3.11 minimum")
        for path in ("pyproject.toml", "uv.lock", "run_experiments.py", "d4", "tests"):
            require((ROOT / path).exists(), f"{path} absent: placer ce script à la racine du dépôt")
        self.report["git-commit"] = self.command("git_commit", ["git", "rev-parse", "HEAD"])
        self.report["git-branch"] = self.command("git_branch", ["git", "branch", "--show-current"])
        self.report["git-status"] = self.command("git_status", ["git", "status", "--short"])
        self.report["uv-lock-sha256"] = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
        import flwr
        import torch
        import numpy
        self.report["versions"] = {"flower": flwr.__version__, "torch": torch.__version__, "numpy": numpy.__version__}
        require(flwr.__version__ == "1.45.0", "Version Flower différente du dépôt audité (1.45.0)")
        require(torch.version.cuda is None, "Le projet de référence utilise PyTorch CPU")
        suffix = ".exe" if os.name == "nt" else ""
        exe = Path(sys.executable).with_name("flwr" + suffix)
        self.flwr = str(exe) if exe.exists() else shutil.which("flwr")
        if not self.args.local_only:
            require(self.flwr is not None, "Exécutable flwr introuvable")
        return self.report["versions"]

    def config(self):
        from d4.config import load_project_config
        cfg = load_project_config(ROOT / "pyproject.toml")
        cfg.update({"learning-backend": "synthetic", "num-server-rounds": self.args.rounds,
                    "min-train-nodes": self.args.clients, "min-available-nodes": self.args.clients,
                    "min-evaluate-nodes": self.args.clients, "dropout-round": 2, "dropout-client": 1,
                    "fraction-train": 1.0, "simulate-dropout": False,
                    "checkpoint-dir": str(self.output / "checkpoints"),
                    "results-dir": str(self.output / "runs")})
        return cfg

    def local_finalization(self):
        """Injecte une erreur d'écriture checkpoint après une agrégation simulée."""
        import d4.federated.server as server
        cfg = self.config()
        cfg.update({"num-server-rounds": 1, "centralized-evaluation": False,
                    "communication-monitoring": False, "save-global-model": True,
                    "export-metrics": True, "results-dir": str(self.output / "fault_finalization")})
        strategy = Mock()
        def start(**kwargs):
            result = SimpleNamespace(arrays=kwargs["initial_arrays"],
                                     train_metrics_clientapp={1: {"train-loss": 0.5}},
                                     evaluate_metrics_clientapp={}, evaluate_metrics_serverapp={})
            kwargs["should_stop"](1, result)
            return result
        strategy.start.side_effect = start
        with patch.object(server, "create_strategy", return_value=strategy), \
             patch.object(server, "save_global_model", side_effect=OSError("test: disque indisponible")):
            try:
                server.run_federated_learning(Mock(), SimpleNamespace(run_config=cfg, run_id=123))
            except OSError:
                pass
            else:
                raise AssertionError("L'erreur d'écriture du checkpoint n'est pas propagée")
        files = list((self.output / "fault_finalization").rglob("metrics.json"))
        require(len(files) == 1, "Export de diagnostic absent")
        state = read_json(files[0])
        require(state.get("status") == "failed", f"Défaut finalisation: statut {state.get('status')!r} au lieu de failed")
        require(state.get("checkpoint-path") is None, "Checkpoint annoncé malgré erreur d'écriture")
        return "Erreur propagée et statut failed enregistré"

    def new_campaign(self, base, quick=False):
        import run_experiments as runner
        cfg = self.config()
        cfg["results-dir"] = str(base)
        args = SimpleNamespace(clients=self.args.clients, rounds=self.args.rounds,
                               dropout_client=1, process_timeout=float(self.args.timeout), quick=quick)
        directory, manifest = runner._new_campaign(cfg, args)
        runner._write_manifest(directory / "manifest.json", manifest)
        return directory, manifest

    def local_timeout_guard(self):
        """Vérifie si le runner réel interdit de continuer après timeout; aucun appel réseau."""
        import run_experiments as runner
        directory, _ = self.new_campaign(self.output / "fault_timeout", quick=True)
        def timeout(*args, **kwargs):
            try:
                raise subprocess.TimeoutExpired("flwr", 1)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Délai local dépassé; état distant inconnu") from exc
        with patch.object(runner, "run_experiment", side_effect=timeout) as fake:
            code = runner.main(["--resume", str(directory)])
        require(code != 0, "Le runner a accepté une campagne échouée")
        require(fake.call_count == 1, f"Défaut timeout: {fake.call_count} tentatives, une seule attendue")
        return "Le runner n'a lancé aucun scénario supplémentaire après le timeout simulé"

    def cli(self, name, *args, timeout=45):
        return self.command(name, [self.flwr, *args, "--format", "json"], timeout, True)

    def runs(self, run_id=None):
        args = ["list", PROFILE]
        if run_id is None:
            args += ["--limit", "1000"]
        if run_id is not None:
            args += ["--run-id", str(run_id)]
        data = self.cli("list_" + uuid4().hex[:8], *args)
        require(isinstance(data.get("runs"), list), "Réponse list invalide")
        return data["runs"]

    def idle(self):
        require(not self.block_remote, "Sécurité: état distant incertain; vérifier manuellement le SuperLink")
        active = [r for r in self.runs() if not str(r.get("status", "")).startswith("finished:")]
        require(not active, f"SuperLink non libre: {[ (r.get('run-id'), r.get('status')) for r in active ]}")
        return "Aucun run actif dans la liste Flower; utiliser une infrastructure dédiée aux tests"

    def state(self, run_id):
        rows = [r for r in self.runs(run_id) if str(r.get("run-id")) == str(run_id)]
        require(len(rows) == 1, f"Run {run_id} introuvable ou ambigu")
        return str(rows[0]["status"])

    def wait(self, run_id, seconds):
        deadline = time.monotonic() + seconds
        while True:
            state = self.state(run_id)
            if state.startswith("finished:"):
                return state
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Run {run_id} encore {state}")
            time.sleep(min(3, max(0, deadline - time.monotonic())))

    def stop_owned(self, run_id):
        """N'arrête que le run explicitement soumis par ce script."""
        try:
            status = self.state(run_id)
            if not status.startswith("finished:"):
                self.cli(f"stop_{run_id}", "stop", str(run_id), PROFILE)
                status = self.wait(run_id, 90)
            require(status.startswith("finished:"), "Arrêt non confirmé")
            self.report.setdefault("remote-stops", []).append({"run-id": run_id, "status": status})
            self.save()
            return status
        except BaseException:
            self.block_remote = True
            print(f"Vérifier manuellement le run {run_id}: flwr list {PROFILE} --run-id {run_id}")
            raise

    def submit(self, label, config):
        import run_experiments as runner
        from d4.config import Settings
        self.idle()
        Settings.from_config(config)
        path = self.output / f"{label}.toml"
        runner.write_run_config(path, config)
        try:
            data = self.cli(f"submit_{label}", "run", ".", PROFILE, "--run-config", str(path), timeout=120)
            run_id = str(data["run-id"])
            require(run_id.isdigit(), "Run ID non valide")
        except BaseException:
            self.block_remote = True
            raise
        self.report.setdefault("submitted-runs", []).append({"test": label, "run-id": run_id})
        self.save()
        return run_id

    def smoke(self, label, strategy, *, monitoring=True, centralized=True, save=True, export=True):
        cfg = self.config()
        cfg.update({"strategy": strategy, "num-server-rounds": 2, "fraction-evaluate": 1.0,
                    "communication-monitoring": monitoring, "centralized-evaluation": centralized,
                    "save-global-model": save, "export-metrics": export,
                    "results-dir": str(self.output / label)})
        run_id = self.submit(label, cfg)
        try:
            status = self.wait(run_id, self.args.timeout)
            require(status == "finished:completed", f"Statut distant: {status}")
        except BaseException:
            self.stop_owned(run_id)
            raise
        if not export:
            require(not list((self.output / label).rglob("metrics.json")), "Export créé alors que désactivé")
            require(not list((self.output / "checkpoints").glob(f"*_{run_id}.pth")), "Checkpoint créé alors que désactivé")
            return {"run-id": run_id, "status": status, "export": False}
        files = list((self.output / label).rglob("metrics.json"))
        require(len(files) == 1, "Export absent ou multiple")
        details = self.verify_run(files[0], cfg, monitoring=monitoring, centralized=centralized,
                                  eval_enabled=True, save=save)
        require(str(details["run-id"]) == run_id, "Le JSON ne correspond pas au run soumis")
        return details

    def verify_run(self, path, cfg, *, monitoring=True, centralized=True, eval_enabled=False, save=True):
        from d4.monitoring.metrics import CSV_FIELDS, load_metrics_json
        from d4.storage.checkpoint import load_global_model
        from d4.learning.backend import get_backend
        from d4.learning.evaluation import create_global_evaluator
        from d4.config import Settings
        from flwr.app import ArrayRecord
        import torch
        data = load_metrics_json(path)
        require(data.get("schema-version") == "1.0", "Version JSON inattendue")
        require(data.get("status") == "completed", f"Statut export: {data.get('status')}")
        rounds = cfg["num-server-rounds"]
        for key in ("strategy", "non-iid", "learning-backend", "num-server-rounds", "simulate-dropout", "fraction-evaluate", "communication-monitoring", "centralized-evaluation", "save-global-model"):
            require(data["config"].get(key) == cfg[key], f"Configuration exportée incorrecte: {key}")
        require(data["completed-rounds"] == rounds, "Nombre de rounds agrégés incorrect")
        require(data["completed-round-ids"] == list(range(1, rounds + 1)), "Rounds agrégés manquants ou dupliqués")
        rows = data["rounds"]
        ids = list(range(0 if centralized else 1, rounds + 1))
        require([r["round"] for r in rows] == ids, "Rounds JSON absents, dupliqués ou désordonnés")
        csv_path = Path(path).with_name("metrics.csv")
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == list(CSV_FIELDS) and len(reader.fieldnames) == 23, "Schéma CSV modifié")
            csv_rows = list(reader)
        require(len(csv_rows) == len(rows), "CSV et JSON incohérents")
        total = 0
        diagnostics = {d["round"]: d for d in data.get("round-diagnostics", [])}
        for r, c in zip(rows, csv_rows):
            i = r["round"]
            for key in CSV_FIELDS:
                val = r.get(key)
                if val is None:
                    require(c[key] == "", f"CSV/JSON {i}/{key}: null incohérent")
                elif type(val) in (int, float):
                    require(math.isclose(float(c[key]), val, rel_tol=1e-9, abs_tol=1e-9), f"CSV/JSON {i}/{key}")
                else:
                    require(c[key] == str(val), f"CSV/JSON {i}/{key}")
            if centralized:
                finite(r["global-accuracy"], "global-accuracy", 0, 1)
                finite(r["global-loss"], "global-loss")
                require(r["global-num-examples"] == cfg["test-num-samples"], "Taille test globale incorrecte")
            else:
                require(r.get("global-accuracy") is None and r.get("global-loss") is None, "Évaluation globale non désactivée")
            if i == 0:
                continue
            finite(r["train-accuracy"], "train-accuracy", 0, 1)
            finite(r["train-loss"], "train-loss")
            if eval_enabled:
                finite(r["eval-accuracy"], "eval-accuracy", 0, 1)
                finite(r["eval-loss"], "eval-loss")
            else:
                require(r.get("eval-accuracy") is None, "Évaluation fédérée non désactivée")
            if not monitoring:
                require(r.get("total-bytes") is None and not diagnostics, "Monitoring non désactivé")
                continue
            expected_error = int(cfg["simulate-dropout"] and i == cfg["dropout-round"])
            n = self.args.clients
            require(r["selected-clients"] == n and r["successful-clients"] == n - expected_error and r["failed-clients"] == expected_error,
                    f"Participation incorrecte au round {i}")
            d = diagnostics[i]
            for key, value in {"received-replies": n, "error-replies": expected_error,
                               "missing-replies": 0, "model-reply-clients": n-expected_error,
                               "accepted-contributions": n-expected_error, "aggregation-succeeded": True}.items():
                require(d.get(key) == value, f"Diagnostic {i}/{key} incorrect")
            if expected_error:
                require(any(f"partition-id={cfg['dropout-client']}" in reason and f"server-round={i}" in reason for reason in d.get("error-details", [])), "Dropout mal attribué")
            for key in ("train-download-bytes", "train-upload-bytes", "eval-download-bytes", "eval-upload-bytes", "download-bytes", "upload-bytes", "total-bytes", "cumulative-bytes"):
                require(type(r[key]) is int and r[key] >= 0, f"Octets invalides: {key}")
            require(r["train-download-bytes"] > 0 and r["train-upload-bytes"] > 0, "Poids non comptabilisés")
            require(r["download-bytes"] == r["train-download-bytes"] + r["eval-download-bytes"], "Download incohérent")
            require(r["upload-bytes"] == r["train-upload-bytes"] + r["eval-upload-bytes"], "Upload incohérent")
            require(r["total-bytes"] == r["download-bytes"] + r["upload-bytes"], "Total octets incohérent")
            total += r["total-bytes"]
            require(r["cumulative-bytes"] == total, "Cumul octets incohérent")
            finite(r["round-duration"], "round-duration")
            require(r["eval-upload-bytes"] == 0, "Poids renvoyés pendant évaluation")
            require((r["eval-download-bytes"] > 0) == eval_enabled, "Octets d'évaluation inattendus")
        checkpoint_path = data.get("checkpoint-path")
        if save:
            require(checkpoint_path and Path(checkpoint_path).is_file(), "Checkpoint manquant")
            require(Path(checkpoint_path).resolve().is_relative_to((self.output / "checkpoints").resolve()), "Checkpoint hors dossier de test")
            model = get_backend(cfg["learning-backend"]).create_model(seed=cfg["model-seed"])
            model, cp = load_global_model(model, checkpoint_path)
            require(str(cp["run_id"]) == data["run-id"] and cp["backend"] == cfg["learning-backend"] and cp["format_version"] == 1, "Métadonnées checkpoint incorrectes")
            require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Poids NaN/Inf dans checkpoint")
            require(not model.training, "Checkpoint restauré hors mode eval")
            if centralized:
                evaluate = create_global_evaluator(Settings.from_config(data["config"]))
                restored = evaluate(rounds, ArrayRecord(model.state_dict()))
                for key in ("global-accuracy", "global-loss"):
                    require(math.isclose(restored[key], rows[-1][key], rel_tol=1e-5, abs_tol=1e-6), f"Checkpoint et métrique finale divergent: {key}")
        else:
            require(checkpoint_path is None, "Checkpoint produit malgré désactivation")
        return {"run-id": data["run-id"], "metrics": str(path), "rounds": rounds,
                "final-accuracy": rows[-1].get("global-accuracy"), "logical-bytes": total if monitoring else None}

    def campaign(self):
        """Exécute le vrai runner, interrompt AVANT le 2e run, puis reprend.

        Une protection locale de test neutralise la continuation après erreur
        du runner audité. Le code de production n'est pas modifié. Le timeout
        simulé hors réseau ci-dessus vérifie séparément son comportement natif.
        """
        import run_experiments as runner
        directory, manifest = self.new_campaign(self.output / "campaigns")
        self.report["campaign-directory"] = str(directory)
        self.save()
        order = manifest["scenario-order"]
        require(len(order) == 6, "Six scénarios attendus")
        original = runner.run_experiment
        successful = []
        deliberate_interrupt = True

        def guarded(experiment, *args, **kwargs):
            if deliberate_interrupt and successful:
                # Aucun run distant n'est soumis pour cette tentative.
                self.idle()
                raise KeyboardInterrupt
            self.idle()
            try:
                result, path = original(experiment, *args, **kwargs)
                run_id = str(result["run-id"])
                require(self.wait(run_id, 90) == "finished:completed", "Run de campagne non terminé correctement")
                successful.append(experiment["name"])
                return result, path
            except BaseException:
                # Le CLI --stream du runner peut perdre le run-id en cas de timeout.
                # Ne pas arrêter un run par supposition; bloquer toute soumission.
                self.block_remote = True
                print(f"État distant à vérifier: flwr list {PROFILE}", flush=True)
                raise

        def abort_after_failure(manifest_path, data, *args, **kwargs):
            self.block_remote = True
            data["status"] = "failed"
            data["finished-at"] = datetime.now(timezone.utc).isoformat()
            runner._write_manifest(manifest_path, data)
            return 1

        with patch.object(runner, "run_experiment", side_effect=guarded), \
             patch.object(runner, "_continue_after_failure", side_effect=abort_after_failure):
            first_code = runner.main(["--resume", str(directory)])
            require(first_code == 130 and not self.block_remote, f"Interruption contrôlée non obtenue: {first_code}")
            first = read_json(directory / "manifest.json")
            require(first["status"] == "interrupted", "Manifeste non marqué interrupted")
            completed = [n for n in order if first["scenarios"][n]["status"] == "completed"]
            require(completed == [order[0]], "Le premier scénario devait être le seul terminé")
            first_attempts = first["scenarios"][order[0]]["attempts"]
            require(len(first_attempts) == 1, "Premier scénario tenté plusieurs fois")
            require(first["scenarios"][order[1]]["status"] == "interrupted", "Deuxième scénario non marqué interrupted")
            # Reprise réelle: premier succès préservé, deuxième tentative créée.
            deliberate_interrupt = False
            self.idle()
            resumed_code = runner.main(["--resume", str(directory)])
            require(resumed_code == 0 and not self.block_remote, f"Reprise échouée: {resumed_code}")
        final = read_json(directory / "manifest.json")
        require(final["status"] == "completed", "Campagne non terminée")
        require(final["scenarios"][order[0]]["attempts"] == first_attempts, "Le premier succès a été modifié ou relancé")
        require(len(final["scenarios"][order[1]]["attempts"]) == 2, "La tentative interrompue n'a pas été conservée")
        require(successful == order, "Les six scénarios n'ont pas été exécutés exactement une fois")
        results = []
        summaries = read_csv(directory / "summary.csv")
        require([s["experiment"] for s in summaries] == order, "Résumé CSV incomplet ou désordonné")
        for name, summary in zip(order, summaries):
            entry = final["scenarios"][name]
            require(entry["status"] == "completed", f"{name}: statut incorrect")
            attempt = entry["attempts"][-1]
            require(attempt["status"] == "completed", f"{name}: tentative non terminée")
            result_path = (directory / attempt["result-json"]).resolve()
            require(result_path.is_relative_to(directory.resolve()), "Résultat hors campagne")
            scenario = next(e for e in runner.EXPERIMENTS if e["name"] == name)
            cfg = {**final["parameters"]["common-config"], **{k:v for k,v in scenario.items() if k != "name"}}
            detail = self.verify_run(result_path, cfg)
            require(str(attempt["run-id"]) == detail["run-id"] == summary["run-id"], f"{name}: run-id incohérent")
            require(int(summary["completed-rounds"]) == self.args.rounds, "Nombre de rounds incorrect dans le résumé")
            require(int(summary["total-failures"]) == int(scenario["simulate-dropout"]), "Échecs incorrects dans le résumé")
            require(int(summary["total-bytes"]) == detail["logical-bytes"], "Octets incorrects dans le résumé")
            require(math.isclose(float(summary["final-accuracy"]), detail["final-accuracy"], abs_tol=1e-9), "Accuracy incorrecte dans le résumé")
            results.append({"scenario": name, **detail})
        self.report["campaign-results"] = results
        self.save()
        return {"directory": str(directory), "scenarios": len(results), "resume": "succès conservés, tentative interrompue conservée", "interruption": "contrôlée avant soumission distante"}

    def remote_timeout(self):
        """Exerce un délai d'attente très court et arrête notre propre run."""
        cfg = self.config()
        cfg.update({"num-server-rounds": 20, "local-epochs": 10,
                    "strategy": "fedavg", "save-global-model": False,
                    "results-dir": str(self.output / "stop_test")})
        run_id = self.submit("stop_test", cfg)
        try:
            try:
                terminal = self.wait(run_id, 1)
            except TimeoutError:
                terminal = self.stop_owned(run_id)
                require(terminal == "finished:stopped", f"Arrêt non confirmé: {terminal}")
                return {"run-id": run_id, "status": terminal, "note": "Test du contrôle distant par le validateur, pas correction du runner de production"}
            else:
                raise AssertionError(f"Run terminé avant injection du timeout: {terminal}; test non concluant")
        except BaseException:
            if not self.block_remote:
                self.stop_owned(run_id)
            raise

    def compare_baseline(self):
        path = self.args.baseline.expanduser().resolve()
        previous = read_csv(path)
        current = read_csv(Path(self.report["campaign-directory"]) / "summary.csv")
        require(len(previous) == len(current) == 6, "Baseline et campagne doivent contenir six scénarios")
        lookup = {r["experiment"]: r for r in previous}
        require(len(lookup) == 6, "Scénarios dupliqués dans la baseline")
        comparison = []
        divergences = []
        for row in current:
            name = row["experiment"]
            require(name in lookup, f"Scénario absent dans la baseline: {name}")
            old = lookup[name]
            for key in ("strategy", "non-iid", "simulate-dropout", "completed-rounds"):
                require(old[key].lower() == row[key].lower(), f"Comparaison non équivalente: {name}/{key}")
            delta_accuracy = abs(float(row["final-accuracy"]) - float(old["final-accuracy"]))
            delta_loss = abs(float(row["final-loss"]) - float(old["final-loss"]))
            bytes_match = int(row["total-bytes"]) == int(old["total-bytes"])
            failures_match = int(row["total-failures"]) == int(old["total-failures"])
            comparison.append({"scenario": name, "accuracy-before": float(old["final-accuracy"]),
                               "accuracy-after": float(row["final-accuracy"]), "delta-accuracy": delta_accuracy,
                               "delta-loss": delta_loss, "bytes-match": bytes_match, "failures-match": failures_match})
            if not (delta_accuracy <= self.args.accuracy_tolerance and delta_loss <= self.args.loss_tolerance and bytes_match and failures_match):
                divergences.append(name)
        self.report["baseline-comparison"] = comparison
        self.save()
        require(not divergences, f"Écarts au-delà des tolérances: {divergences}")
        return {"baseline": str(path), "scenarios": len(comparison), "accuracy-tolerance": self.args.accuracy_tolerance,
                "loss-tolerance": self.args.loss_tolerance, "note": "Vérifier manuellement mêmes données, seeds, hyperparamètres, clients et versions"}

    def run(self):
        py = sys.executable
        try:
            prepared = self.check("Environnement et provenance", self.prepare)
            if not prepared:
                return
            dependencies = self.check("Dépendances", lambda: self.command("pip_check", [py, "-m", "pip", "check"]))
            self.check("Ruff lint", lambda: self.command("ruff_check", [py, "-m", "ruff", "check", "d4", "tests", "run_experiments.py"]))
            self.check("Ruff format", lambda: self.command("ruff_format", [py, "-m", "ruff", "format", "--check", "d4", "tests", "run_experiments.py"]))
            local = self.check("Suite pytest et couverture", lambda: self.command("pytest", [py, "-m", "pytest", "-v", "--cov=d4", "--cov-report=term-missing", "--junitxml", str(self.output / "pytest.xml")], 900).splitlines()[-1])
            if not (dependencies and local):
                self.record("Tests supplémentaires et distribués", "SKIP", "Dépendances ou tests locaux en échec")
                return
            # Ces deux tests peuvent légitimement échouer sur d3b6581.
            self.check("N02 — Finalisation serveur: injection d'une erreur de checkpoint", self.local_finalization)
            self.check("N01 — Timeout: arrêt de la campagne après erreur simulée", self.local_timeout_guard)
            if self.args.local_only:
                self.record("Campagne et tests réseau", "SKIP", "Mode --local-only")
                return
            if not self.check("SuperLink disponible et sans run actif", self.idle):
                self.record("Campagne et tests réseau", "SKIP", "SuperLink indisponible ou occupé")
                return
            campaign_ok = self.check("Six scénarios Flower + reprise contrôlée + exports/checkpoints", self.campaign)
            if not campaign_ok:
                self.block_remote = True
            if self.block_remote:
                self.record("Tests réseau supplémentaires", "SKIP", "Campagne échouée: aucun nouveau run lancé. Vérifier Flower manuellement.")
            else:
                for name, fn in [
                    ("FedAvg: évaluation fédérée", lambda: self.smoke("fedavg_eval", "fedavg")),
                    ("FedProx: évaluation fédérée", lambda: self.smoke("fedprox_eval", "fedprox")),
                    ("Sans monitoring ni évaluation centrale ni checkpoint", lambda: self.smoke("optional_off", "fedavg", monitoring=False, centralized=False, save=False)),
                    ("Sans export ni checkpoint", lambda: self.smoke("export_off", "fedprox", save=False, export=False)),
                    ("Timeout réel et arrêt du run appartenant au validateur", self.remote_timeout),
                ]:
                    if self.block_remote:
                        self.record(name, "SKIP", "État distant incertain")
                    else:
                        self.check(name, fn)
            if self.args.baseline and campaign_ok:
                self.check("Comparaison avec baseline R01", self.compare_baseline)
            else:
                self.record("Comparaison avec baseline R01", "SKIP", "Fournir --baseline ou réussir la campagne")
        except KeyboardInterrupt:
            self.record("Validation", "INTERRUPTED", "Vérifier les runs actifs avant une nouvelle exécution")
        except Exception as exc:
            self.record("Validation", "FAIL", f"{type(exc).__name__}: {exc}")

    def finish(self):
        counts = {s: sum(c["status"] == s for c in self.report["checks"]) for s in ("PASS", "FAIL", "SKIP", "INTERRUPTED")}
        complete = not self.args.local_only and not any(counts[s] for s in ("FAIL", "SKIP", "INTERRUPTED"))
        self.report.update({"finished-at": datetime.now(timezone.utc).isoformat(), "counts": counts,
                            "status": "failed" if counts["FAIL"] else "validated" if complete else "incomplete",
                            "remote-state-uncertain": self.block_remote,
                            "scope": "Prototype synthétique D4; aucune certification HAR, DP, MQTT ou production"})
        self.save()
        lines = ["# Rapport de validation D4", "", f"Commit local : {self.report.get('git-commit', '?')}",
                 f"Statut : {self.report['status']}", "", "| Test | Statut |", "|---|---|"]
        lines += [f"| {c['test']} | {c['status']} |" for c in self.report["checks"]]
        lines += ["", f"Résultats : {counts}", "", "Consulter rapport_validation.json et les fichiers .log pour les détails.",
                  "Aucun tag, commit ou push automatique.", "Les résultats ne concernent que le prototype synthétique."]
        (self.output / "rapport_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n=== BILAN ===\n{counts}\nRapport : {self.output / 'rapport_validation.json'}", flush=True)
        if self.block_remote:
            print(f"ATTENTION: vérifier flwr list {PROFILE}; aucun run inconnu n'a été arrêté.")
        if counts["INTERRUPTED"]:
            return 130
        if counts["FAIL"]:
            return 1
        return 2 if not complete and not self.args.local_only else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true", help="Tests locaux et injections de panne, sans Flower distant")
    parser.add_argument("--clients", type=int, default=2, help="SuperNodes déjà démarrés (défaut: 2, partitions 0..N-1)")
    parser.add_argument("--rounds", type=int, default=3, help="Rounds par scénario de campagne (au moins 2)")
    parser.add_argument("--timeout", type=float, default=900, help="Délai maximal par run, secondes")
    parser.add_argument("--baseline", type=Path, help="Ancien summary.csv R01, même configuration scientifique")
    parser.add_argument("--output", type=Path, help="Racine des rapports (défaut: ~/d4-results/validation)")
    parser.add_argument("--accuracy-tolerance", type=float, default=0.01, help="Écart absolu maximal d'accuracy (0.01 = 1 point)")
    parser.add_argument("--loss-tolerance", type=float, default=0.01, help="Écart absolu maximal de loss")
    args = parser.parse_args()
    if args.clients < 2 or args.rounds < 2:
        parser.error("Il faut au moins deux clients et deux rounds pour tester le dropout.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Le timeout doit être positif et fini.")
    for tolerance in (args.accuracy_tolerance, args.loss_tolerance):
        if not math.isfinite(tolerance) or tolerance < 0:
            parser.error("Les tolérances doivent être positives ou nulles et finies.")
    validator = Validator(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(validator.output / "validation.log", encoding="utf-8")])
    print(f"Dossier de validation: {validator.output}")
    if not args.local_only:
        print(f"Utiliser uniquement le SuperLink local de test '{PROFILE}', avec {args.clients} SuperNodes prêts, sans autre campagne en parallèle.")
    validator.run()
    return validator.finish()


if __name__ == "__main__":
    raise SystemExit(main())
