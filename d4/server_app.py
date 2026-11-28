# Importation de notre fonction d'export des métriques.
from d4.metrics import export_metrics
# Importation de notre fonction de sauvegarde.
from d4.checkpoint import save_global_model
# Importation des stratégies enrichies
# avec notre mécanisme de mesure.
from d4.communication import (
    MonitoredFedAvg,
    MonitoredFedProx
)
# MetricRecord permet de transmettre et de stocker
# les métriques numériques de l'évaluation globale.
from flwr.app import MetricRecord

# Importation de DataLoader pour préparer
# les batches du jeu de test global.
from torch.utils.data import DataLoader

# Réutilisation de notre fonction de génération
# des données artificielles.
from d4.data import load_data

# Réutilisation de notre fonction d'évaluation PyTorch.
from d4.train import evaluate
import torch
# Importation des composants de la nouvelle API Flower.

# ArrayRecord : format utilisé pour transporter
# les paramètres du modèle entre les clients et le serveur.
#
# ConfigRecord : permet de transmettre des configurations.
#
# Context : permet d'accéder aux informations
# et aux réglages de l'expérience.
from flwr.app import ArrayRecord, ConfigRecord, Context

# Grid : interface permettant au serveur
# de communiquer avec les différents clients.
#
# ServerApp : représente notre application serveur.
from flwr.serverapp import Grid, ServerApp

# Importation de la version moderne de FedAvg.
# Importation des deux stratégies modernes de Flower.
from flwr.serverapp.strategy import FedAvg, FedProx

# Importation de notre modèle PyTorch temporaire.
from d4.model import Net


# ==================================================
# 1. CRÉATION DE L'APPLICATION SERVEUR
# ==================================================

# Création d'une instance de ServerApp.
# Flower utilisera cet objet pour exécuter
# notre logique d'apprentissage fédéré.
app = ServerApp()


# ==================================================
# 2. POINT D'ENTRÉE DU SERVEUR
# ==================================================

# Le décorateur @app.main() indique à Flower
# quelle fonction exécuter au démarrage de ServerApp.
#
# grid : permet de communiquer avec les clients.
# context : contient la configuration de l'expérience.
@app.main()
def main(grid: Grid, context: Context):

    # ==================================================
    # 3. RÉCUPÉRATION DE LA CONFIGURATION
    # ==================================================

    # context.run_config contient les paramètres définis
    # dans la section [tool.flwr.app.config].
    #
    # On utilise une variable plus courte pour faciliter
    # la lecture de notre code.
    cfg = context.run_config

    # Nombre de rounds fédérés.
    num_rounds = cfg["num-server-rounds"]

    # Nombre d'epochs locales par round.
    local_epochs = cfg["local-epochs"]

    # Affichage de la configuration complète de l'expérience.
    # Cela facilite le débogage et la vérification des réglages.
    print("Configuration de l'expérience :")

    for key, value in cfg.items():
        print(f"  {key} : {value}")


    # ==================================================
    # 4. INITIALISATION DU MODÈLE GLOBAL
    # ==================================================

    # Initialisation reproductible du modèle global.
    # Deux expériences utilisant la même graine
    # commencent avec les mêmes paramètres initiaux.
    torch.manual_seed(cfg["model-seed"])

    # Création du modèle global PyTorch.
    # Les poids et les biais sont initialisés par PyTorch.
    global_model = Net()

    # state_dict() contient les tenseurs du modèle.
    #
    # ArrayRecord convertit ces tenseurs
    # vers un format exploitable par Flower.
    #
    # Contrairement à l'ancienne API, nous n'avons
    # pas besoin de passer manuellement par NumPy.
    initial_arrays = ArrayRecord(
        global_model.state_dict()
    )


   # ==================================================
    # SÉLECTION DE LA STRATÉGIE D'APPRENTISSAGE
    # ==================================================

    # Lecture de la stratégie choisie dans pyproject.toml.
    strategy_name = context.run_config["strategy"]

    # Lecture du coefficient proximal.
    proximal_mu = context.run_config["proximal-mu"]

    # Configuration commune aux deux stratégies.
    # Cela permet de conserver les mêmes conditions
    # de participation pour nos futures comparaisons.
    # ==================================================
    # CONFIGURATION COMMUNE À FEDAVG ET FEDPROX
    # ==================================================

    common_config = {

        # Proportion des clients sélectionnés
        # pour l'entraînement local.
        "fraction_train": cfg["fraction-train"],

        # Proportion des clients sélectionnés
        # pour l'évaluation du modèle global.
        "fraction_evaluate": cfg["fraction-evaluate"],

        # Nombre minimal de clients à sélectionner
        # pour chaque phase.
        "min_train_nodes": cfg["min-train-nodes"],
        "min_evaluate_nodes": cfg["min-evaluate-nodes"],

        # Nombre minimal de clients disponibles
        # avant de commencer la sélection.
        "min_available_nodes": cfg["min-available-nodes"],

        # Clé utilisée pour effectuer la moyenne pondérée.
        "weighted_by_key": "num-examples"
    }

    # Vérification de l'activation du monitoring.
    monitoring = cfg["communication-monitoring"]

    # Sélection de FedAvg.
    if strategy_name == "fedavg":

        # Choix entre la stratégie originale
        # et la stratégie avec monitoring.
        strategy_class = (
            MonitoredFedAvg if monitoring else FedAvg
        )

        strategy = strategy_class(**common_config)

    # Sélection de FedProx.
    elif strategy_name == "fedprox":

        strategy_class = (
            MonitoredFedProx if monitoring else FedProx
        )

        # Conservation du coefficient proximal.
        strategy = strategy_class(
            **common_config,
            proximal_mu=proximal_mu
        )

    else:
        raise ValueError(
            f"Stratégie inconnue : {strategy_name}"
        )
    # Protection contre une configuration incorrecte.


    # ==================================================
    # CONFIGURATION TRANSMISE AUX CLIENTS
    # ==================================================

    # Le serveur sélectionne les paramètres dont
    # les clients ont besoin pour leur entraînement local.
    #
    # ConfigRecord permet de transporter ces paramètres
    # dans les messages Flower.
    train_config = ConfigRecord({

        # Hyperparamètres d'entraînement.
        "local-epochs": local_epochs,
        "learning-rate": cfg["learning-rate"],
        "batch-size": cfg["batch-size"],

        # Configuration des données.
        "num-samples": cfg["num-samples"],
        "non-iid": cfg["non-iid"],
        "non-iid-ratio": cfg["non-iid-ratio"],
        "data-seed": cfg["data-seed"],

        # Configuration des défaillances simulées.
        "simulate-dropout": cfg["simulate-dropout"],
        "dropout-client": cfg["dropout-client"],
        "dropout-round": cfg["dropout-round"]
    })

    # ==================================================
    # 7. LANCEMENT DE L'APPRENTISSAGE FÉDÉRÉ
    # ==================================================

    # Affichage de la stratégie sélectionnée.
    print(f"Démarrage de {strategy_name}...")
    # ==================================================
    # PRÉPARATION DE L'ÉVALUATION CENTRALISÉE
    # ==================================================

    # Par défaut, aucune fonction d'évaluation
    # centralisée n'est utilisée.
    evaluate_fn = None

    # Vérification de l'activation de cette fonctionnalité.
    if cfg["centralized-evaluation"]:

        # Génération d'un jeu de test indépendant.
        #
        # On utilise un identifiant réservé (100000)
        # pour le distinguer des partitions des clients.
        #
        # non_iid=False : le test suit la distribution
        # générale de notre problème artificiel,
        # même si les clients utilisent des données non-IID.
        test_data = load_data(
            client_id=100000,
            num_samples=cfg["test-num-samples"],
            non_iid=False,
            batch_size=cfg["test-batch-size"],
            seed=cfg["test-seed"]
        )
            # ==================================================
        # FONCTION D'ÉVALUATION DU MODÈLE GLOBAL
        # ==================================================

        # Flower appellera automatiquement cette fonction.
        #
        # server_round : numéro du round actuel.
        # arrays : paramètres du modèle global.
        def global_evaluate(
            server_round: int,
            arrays: ArrayRecord
        ) -> MetricRecord:

            # Création d'une instance du réseau de neurones
            # réservée à l'évaluation.
            model = Net()

            # Chargement des paramètres globaux obtenus
            # après l'agrégation FedAvg ou FedProx.
            model.load_state_dict(
                arrays.to_torch_state_dict()
            )

            # Évaluation du modèle global sur le jeu
            # de test fixe du serveur.
            #
            # Cette fonction ne modifie pas les paramètres.
            loss, accuracy = evaluate(
                model,
                global_testloader
            )

            # Affichage des résultats dans le terminal.
            print(f"--- Évaluation globale : Round {server_round} ---")
            print(f"Global Loss : {loss:.4f}")
            print(f"Global Accuracy : {accuracy:.2%}")

            # Retour des métriques dans le format Flower.
            #
            # Flower conservera automatiquement
            # ces valeurs dans les résultats de l'expérience.
            return MetricRecord({
                "global-loss": loss,
                "global-accuracy": accuracy,
                "num-examples": len(global_testloader.dataset)
            })

        # Transmission de la fonction d'évaluation à Flower.
        evaluate_fn = global_evaluate
        # Création d'un DataLoader spécifique au test.
        #
        # shuffle=False : inutile de mélanger les données
        # puisque nous ne réalisons aucun entraînement.
        #
        # Le dataset est généré une seule fois
        # et reste identique pendant tous les rounds.
        global_testloader = DataLoader(
            test_data.dataset,
            batch_size=cfg["test-batch-size"],
            shuffle=False
        )

        print("Évaluation centralisée activée.")
        print(f"Observations de test : {len(global_testloader.dataset)}")
    # strategy.start() organise automatiquement :
    #
    # 1. La sélection des clients.
    # 2. L'envoi du modèle global.
    # 3. La réception des paramètres entraînés.
    # 4. L'agrégation FedAvg.
    # 5. L'évaluation fédérée.
    # 6. La répétition du cycle pendant plusieurs rounds.

    # ==================================================
    # SUIVI DES ROUNDS TERMINÉS
    # ==================================================

    # Liste des rounds réellement terminés.
    # Elle fonctionne même lorsque le monitoring réseau
    # ou l'évaluation centralisée sont désactivés.
    completed_rounds = []


    # Flower appelle cette fonction à la fin de chaque round.
    def on_round_end(server_round, result):

        # Enregistrement du numéro du round terminé.
        completed_rounds.append(server_round)

        # Si le monitoring est activé, nous conservons
        # le mécanisme développé dans communication.py.
        if monitoring:
            strategy.report_round(
                server_round,
                result
            )

        # False indique à Flower de poursuivre
        # l'apprentissage fédéré.
        return False

    # ==================================================
    # LANCEMENT DE L'APPRENTISSAGE FÉDÉRÉ
    # ==================================================

    result = strategy.start(

        # Interface de communication.
        grid=grid,

        # Paramètres initiaux du modèle global.
        initial_arrays=initial_arrays,

        # Configuration envoyée aux clients.
        train_config=train_config,

        # Nombre de rounds fédérés.
        num_rounds=num_rounds,

        # Délai maximal d'attente des réponses.
        timeout=cfg["round-timeout"],

        # Évaluation centralisée.
        evaluate_fn=evaluate_fn,

        # Fonction exécutée à la fin de chaque round.
        should_stop=on_round_end
    )


    # ==================================================
    # BILAN FINAL DES COMMUNICATIONS
    # ==================================================

    if monitoring:

        # Récupération de l'historique des mesures.
        history = strategy.communication_history

        # Volume total de l'expérience.
        total_bytes = strategy.cumulative_bytes

        # Somme des durées de tous les rounds.
        total_duration = sum(
            row["round-duration"] for row in history
        )

        print("\n===== COMMUNICATION SUMMARY =====")

        print(f"Nombre de rounds : {len(history)}")

        print(f"Volume total : {total_bytes} octets")

        # Conversion des octets en Kio.
        print(f"Volume total : {total_bytes / 1024:.2f} Kio")

        print(f"Durée cumulée : {total_duration:.2f} s")

        print("=================================\n")

    # ==================================================
    # 8. RÉCUPÉRATION DU MODÈLE FINAL
    # ==================================================

    # result.arrays contient les paramètres globaux
    # obtenus après le dernier round.
    #
    # to_torch_state_dict() reconvertit les paramètres
    # Flower vers le format PyTorch.
    global_model.load_state_dict(
        result.arrays.to_torch_state_dict()
    )

    # ==================================================
    # SAUVEGARDE DU MODÈLE GLOBAL FINAL
    # ==================================================
    # Aucun modèle sauvegardé pour le moment.
    filepath = None
    # Vérifier si la sauvegarde est activée
    # dans la configuration de l'expérience.
    if cfg["save-global-model"]:

        # Sauvegarde du modèle global obtenu
        # après la dernière agrégation.
        filepath = save_global_model(

            # Modèle PyTorch global entraîné.
            model=global_model,

            # Configuration de l'expérience.
            config=cfg,

            # Identifiant unique fourni par Flower.
            run_id=context.run_id
        )
    
        # Affichage du chemin du modèle sauvegardé.
        print("\n===== MODEL CHECKPOINT =====")
        print("Modèle global sauvegardé avec succès.")
        print(f"Chemin : {filepath}")
        print("============================\n")
    # ==================================================
    # EXPORT DES MÉTRIQUES DE L'EXPÉRIENCE
    # ==================================================

    # Vérification de l'activation de l'export.
    if cfg["export-metrics"]:

        # Si le monitoring réseau est activé,
        # nous récupérons son historique.
        #
        # Sinon, nous utilisons une liste vide.
        communication_history = (
            strategy.communication_history
            if monitoring
            else []
        )

        # Sauvegarde des résultats de l'expérience.
        csv_path, json_path = export_metrics(

            # Résultats retournés par Flower.
            result=result,

            # Configuration complète de l'expérience.
            config=cfg,

            # Identifiant unique de cette exécution.
            run_id=context.run_id,

            # Historique des communications.
            communication_history=communication_history,

            # Liste des rounds réellement terminés.
            completed_rounds=completed_rounds,

            # Chemin du modèle global sauvegardé.
            checkpoint_path=filepath
        )

        # Affichage des chemins des fichiers.
        print("\n===== METRICS EXPORT =====")

        print("Métriques sauvegardées avec succès.")

        print(f"CSV  : {csv_path}")
        print(f"JSON : {json_path}")

        print("==========================\n")
    print("Apprentissage fédéré terminé.")