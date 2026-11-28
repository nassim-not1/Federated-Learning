# perf_counter permet de mesurer précisément
# la durée d'une opération en secondes.
from time import perf_counter

# Importation des stratégies modernes de Flower.
from flwr.serverapp.strategy import FedAvg, FedProx


# ==================================================
# 1. CLASSE DE MESURE DES COMMUNICATIONS
# ==================================================

# Cette classe ajoute des fonctionnalités de mesure
# aux stratégies FedAvg et FedProx.
#
# Elle ne modifie pas leurs algorithmes d'agrégation.
class CommunicationMonitor:

    def __init__(self, *args, **kwargs):

        # Initialisation de la stratégie Flower parente.
        super().__init__(*args, **kwargs)

        # Historique des mesures de chaque round.
        self.communication_history = []

        # Volume cumulé depuis le début de l'expérience.
        self.cumulative_bytes = 0


    # ==================================================
    # 2. CALCUL DE LA TAILLE DES PARAMÈTRES
    # ==================================================

    def count_model_bytes(self, messages):

        total_bytes = 0

        # Parcours de tous les messages Flower.
        for msg in messages:

            # Un message d'erreur ne contient pas
            # de paramètres exploitables.
            if msg.has_error():
                continue

            # Récupération de l'ArrayRecord contenant
            # les poids et les biais du modèle.
            arrays = msg.content.get(self.arrayrecord_key)

            # Certains messages contiennent uniquement
            # des métriques, notamment après l'évaluation.
            if arrays is not None:

                # Méthode native de Flower permettant
                # de connaître la taille de l'ArrayRecord.
                total_bytes += arrays.count_bytes()

        return total_bytes


    # ==================================================
    # 3. ENVOI DU MODÈLE POUR L'ENTRAÎNEMENT
    # ==================================================

    def configure_train(
        self, server_round, arrays, config, grid
    ):

        # Enregistrement du moment où le round commence.
        self.round_start_time = perf_counter()

        # Réinitialisation des compteurs du round.
        self.train_download_bytes = 0
        self.train_upload_bytes = 0
        self.eval_download_bytes = 0
        self.eval_upload_bytes = 0

        self.selected_clients = 0
        self.successful_clients = 0
        self.failed_clients = 0

        # Appel de la méthode originale de Flower.
        #
        # Elle sélectionne les clients et prépare
        # les messages contenant le modèle global.
        messages = list(
            super().configure_train(
                server_round, arrays, config, grid
            )
        )

        # Chaque message correspond à un client sélectionné.
        self.selected_clients = len(messages)

        # Calcul du volume des modèles destinés aux clients.
        self.train_download_bytes = self.count_model_bytes(
            messages
        )

        # Retour des messages à Flower pour leur envoi.
        return messages


    # ==================================================
    # 4. RÉCEPTION DES MODÈLES LOCAUX
    # ==================================================

    def aggregate_train(self, server_round, replies):

        # Conversion des réponses en liste afin
        # de pouvoir les parcourir plusieurs fois.
        replies = list(replies)

        # Calcul du volume des paramètres reçus.
        self.train_upload_bytes = self.count_model_bytes(
            replies
        )

        # Comptage des réponses contenant un modèle.
        self.successful_clients = sum(
            1 for msg in replies
            if not msg.has_error()
            and msg.content.get(self.arrayrecord_key) is not None
        )

        # Clients sélectionnés n'ayant pas retourné
        # de contribution exploitable.
        self.failed_clients = (
            self.selected_clients - self.successful_clients
        )

        # Flower effectue normalement l'agrégation
        # FedAvg ou FedProx.
        #
        # Notre mécanisme de mesure ne change pas
        # le résultat de cette opération.
        return super().aggregate_train(
            server_round, replies
        )


    # ==================================================
    # 5. ENVOI DU MODÈLE POUR L'ÉVALUATION FÉDÉRÉE
    # ==================================================

    def configure_evaluate(
        self, server_round, arrays, config, grid
    ):

        # Flower prépare les messages d'évaluation.
        messages = list(
            super().configure_evaluate(
                server_round, arrays, config, grid
            )
        )

        # Mesure du volume des modèles envoyés
        # aux clients pour l'évaluation.
        #
        # Si fraction-evaluate = 0.0,
        # la liste est vide et le volume vaut zéro.
        self.eval_download_bytes = self.count_model_bytes(
            messages
        )

        return messages


    # ==================================================
    # 6. RÉCEPTION DES RÉSULTATS D'ÉVALUATION
    # ==================================================

    def aggregate_evaluate(self, server_round, replies):

        replies = list(replies)

        # Mesure des éventuels paramètres reçus.
        #
        # Dans notre implémentation, les clients
        # renvoient uniquement des métriques après
        # l'évaluation : cette valeur sera donc zéro.
        self.eval_upload_bytes = self.count_model_bytes(
            replies
        )

        # Agrégation normale des métriques par Flower.
        return super().aggregate_evaluate(
            server_round, replies
        )


    # ==================================================
    # 7. CALCUL DES MÉTRIQUES À LA FIN DU ROUND
    # ==================================================

    def report_round(self, server_round, result):

        # Durée du round, incluant l'entraînement,
        # les communications, l'agrégation et l'évaluation.
        round_duration = (
            perf_counter() - self.round_start_time
        )

        # Volume total descendant : serveur vers clients.
        download_bytes = (
            self.train_download_bytes
            + self.eval_download_bytes
        )

        # Volume total montant : clients vers serveur.
        upload_bytes = (
            self.train_upload_bytes
            + self.eval_upload_bytes
        )

        # Volume total des paramètres du round.
        total_bytes = download_bytes + upload_bytes

        # Actualisation du volume cumulé.
        self.cumulative_bytes += total_bytes

        # Regroupement des résultats dans un dictionnaire.
        metrics = {
            "round": server_round,

            "train-download-bytes": self.train_download_bytes,
            "train-upload-bytes": self.train_upload_bytes,

            "eval-download-bytes": self.eval_download_bytes,
            "eval-upload-bytes": self.eval_upload_bytes,

            "download-bytes": download_bytes,
            "upload-bytes": upload_bytes,
            "total-bytes": total_bytes,

            "cumulative-bytes": self.cumulative_bytes,

            "round-duration": round_duration,

            "selected-clients": self.selected_clients,
            "successful-clients": self.successful_clients,
            "failed-clients": self.failed_clients
        }

        # Récupération de l'accuracy globale calculée
        # par notre évaluation centralisée, si activée.
        global_metrics = result.evaluate_metrics_serverapp.get(
            server_round
        )

        if global_metrics is not None:
            metrics["global-accuracy"] = global_metrics[
                "global-accuracy"
            ]
            metrics["global-loss"] = global_metrics[
                "global-loss"
            ]

        # Sauvegarde des mesures en mémoire.
        self.communication_history.append(metrics)

        # Affichage des résultats du round.
        print("\n--- COMMUNICATION METRICS ---")

        for key, value in metrics.items():

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        print("-----------------------------\n")

        # Flower utilise cette fonction comme callback
        # de fin de round via should_stop.
        #
        # False signifie que l'apprentissage doit continuer.
        return False


# ==================================================
# 8. CRÉATION DES STRATÉGIES AVEC MONITORING
# ==================================================

# Héritage multiple :
# CommunicationMonitor apporte les mesures.
# FedAvg apporte l'algorithme original.
class MonitoredFedAvg(CommunicationMonitor, FedAvg):
    pass


# Même principe pour FedProx.
class MonitoredFedProx(CommunicationMonitor, FedProx):
    pass