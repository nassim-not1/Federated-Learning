# Importation des composants de la Message API de Flower.
from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
    Error
)

# Importation de la classe moderne ClientApp.
from flwr.clientapp import ClientApp

# Importation de notre modèle PyTorch.
from d4.model import Net

# Importation de la fonction de génération des données.
from d4.data import load_data

# Importation de nos fonctions d'entraînement et d'évaluation.
#
# On utilise des alias pour éviter les conflits de noms
# avec les fonctions train() et evaluate() de ClientApp.
from d4.train import train as train_fn
from d4.train import evaluate as evaluate_fn


# ==================================================
# 1. CRÉATION DE L'APPLICATION CLIENT
# ==================================================

# Cet objet contient la logique exécutée sur chaque client.
# Tous nos clients utiliseront le même code,
# mais chacun possédera ses propres données locales.
app = ClientApp()


# ==================================================
# 2. ENTRAÎNEMENT LOCAL
# ==================================================

# Ce décorateur indique à Flower que cette fonction
# doit être exécutée lorsque le serveur demande
# un entraînement local.
#
# msg : message reçu du serveur.
# context : informations et configuration du client.
@app.train()
def train(msg: Message, context: Context):

    # ==================================================
    # SIMULATION D'UNE DÉFAILLANCE DU CLIENT
    # ==================================================

    # Récupération de l'identifiant de ce client.
    client_id = context.node_config["partition-id"]

    # Récupération de la configuration envoyée
    # par le serveur.
    config = msg.content["config"]

    # Flower ajoute automatiquement le numéro
    # du round dans la configuration.
    server_round = config["server-round"]

    # Vérifier si la simulation est activée.
    simulate_dropout = config.get(
        "simulate-dropout", False
    )

    # Identifier le client qui devra échouer.
    dropout_client = config.get("dropout-client", 1)

    # Identifier le round de la défaillance.
    dropout_round = config.get("dropout-round", 2)

    # Les trois conditions doivent être vérifiées :
    #
    # 1. La simulation est activée.
    # 2. Nous sommes sur le client sélectionné.
    # 3. Nous sommes dans le round sélectionné.
    if (
        simulate_dropout
        and client_id == dropout_client
        and server_round == dropout_round
    ):

        print(
            f"Client {client_id} : "
            f"défaillance simulée au round {server_round}"
        )

        # Le client interrompt son entraînement
        # et ne retourne aucun paramètre.
        #
        # Le serveur reçoit un message d'erreur
        # au lieu d'une contribution normale.
        return Message(
            error=Error(
                code=1000,
                reason="Défaillance simulée du client"
            ),
            reply_to=msg
        )

    # ==================================================
    # ENTRAÎNEMENT NORMAL
    # ==================================================

    model = Net()

    # Récupération des paramètres globaux envoyés
    # par le serveur dans le message.
    #
    # to_torch_state_dict() convertit les paramètres
    # du format Flower vers le format PyTorch.
    global_weights = msg.content["arrays"].to_torch_state_dict()

    # Remplacement des paramètres initiaux du modèle local
    # par les paramètres reçus du serveur.
    model.load_state_dict(global_weights)


    # ==================================================
    # B. CHARGEMENT DES DONNÉES LOCALES
    # ==================================================

    # Lecture des paramètres envoyés par le serveur.
    num_samples = config["num-samples"]
    batch_size = config["batch-size"]
    non_iid = config["non-iid"]
    non_iid_ratio = config["non-iid-ratio"]
    data_seed = config["data-seed"]

    # Génération des données locales en fonction
    # de la configuration de l'expérience.
    trainloader = load_data(

        # Identifiant unique de la partition locale.
        client_id=client_id,

        # Nombre d'observations d'entraînement.
        num_samples=num_samples,

        # Activation ou désactivation du non-IID.
        non_iid=non_iid,

        # Taille des batches.
        batch_size=batch_size,

        # Proportion de la classe dominante.
        non_iid_ratio=non_iid_ratio,

        # Graine pour la génération reproductible.
        seed=data_seed
    )
    # ==================================================
    # C. RÉCUPÉRATION DES HYPERPARAMÈTRES
    # ==================================================

    # Nombre d'epochs locales demandé par le serveur.
    local_epochs = config["local-epochs"]

    # Taille du pas d'apprentissage.
    learning_rate = config["learning-rate"]

    # Coefficient proximal.
    # FedAvg : la valeur est absente, donc mu = 0.
    # FedProx : la valeur est envoyée par la stratégie.
    mu = config.get("proximal-mu", 0.0)

    # Affichage des paramètres réellement reçus.
    print(f"--- Configuration du client {client_id} ---")
    print(f"Round : {server_round}")
    print(f"Epochs : {local_epochs}")
    print(f"Learning rate : {learning_rate}")
    print(f"Batch size : {batch_size}")
    print(f"Nombre d'observations : {num_samples}")
    print(f"Non-IID : {non_iid}")
    print(f"Ratio non-IID : {non_iid_ratio}")
    print(f"Mu : {mu}")

    # ==================================================
    # D. ENTRAÎNEMENT LOCAL
    # ==================================================

    # Tous les hyperparamètres nécessaires sont
    # maintenant transmis à la fonction d'entraînement.
    train_fn(
        model,
        trainloader,
        epochs=local_epochs,
        mu=mu,
        learning_rate=learning_rate
    )

    # Mesure des performances sur les données
    # d'entraînement après la dernière epoch.
    train_loss, train_accuracy = evaluate_fn(
        model,
        trainloader
    )


    # --------------------------------------------------
    # E. PRÉPARATION DES PARAMÈTRES ACTUALISÉS
    # --------------------------------------------------

    # Conversion des paramètres entraînés du modèle
    # PyTorch vers le format de communication Flower.
    model_record = ArrayRecord(model.state_dict())


    # --------------------------------------------------
    # F. PRÉPARATION DES MÉTRIQUES
    # --------------------------------------------------

    # MetricRecord contient les résultats numériques
    # que nous souhaitons transmettre au serveur.
    metrics = MetricRecord({

        # Perte sur les données d'entraînement.
        "train-loss": train_loss,

        # Proportion de prédictions correctes.
        "train-accuracy": train_accuracy,

        # Nombre d'observations locales.
        #
        # FedAvg utilise cette valeur pour calculer
        # la moyenne pondérée des paramètres.
        "num-examples": len(trainloader.dataset)
    })


    # --------------------------------------------------
    # G. ENVOI DE LA RÉPONSE AU SERVEUR
    # --------------------------------------------------

    # RecordDict regroupe les différents éléments
    # que nous voulons transmettre dans le message.
    content = RecordDict({
        "arrays": model_record,
        "metrics": metrics
    })

    # Création d'un message de réponse.
    #
    # reply_to=msg indique que ce message répond
    # à la demande initiale du serveur.
    #
    # Aucune donnée brute d'entraînement n'est envoyée.
    return Message(
        content=content,
        reply_to=msg
    )


# ==================================================
# 3. ÉVALUATION DU MODÈLE GLOBAL
# ==================================================

# Cette fonction est exécutée lorsque le serveur
# demande aux clients d'évaluer le modèle global
# obtenu après l'agrégation.
@app.evaluate()
def evaluate(msg: Message, context: Context):

    # Création du modèle PyTorch.
    model = Net()

    # Chargement des paramètres globaux reçus.
    model.load_state_dict(
        msg.content["arrays"].to_torch_state_dict()
    )

    # Récupération de l'identifiant du client.
    client_id = context.node_config["partition-id"]

    # Génération de 100 observations de test.
    #
    # On ajoute 10000 à l'identifiant pour utiliser
    # une graine différente de celle de l'entraînement.
    #
    # Ainsi, le modèle est évalué sur des observations
    # distinctes des données utilisées pour apprendre.
    testloader = load_data(
        client_id=10000 + client_id,
        num_samples=100
    )

    # Évaluation du modèle sans modifier ses paramètres.
    loss, accuracy = evaluate_fn(
        model,
        testloader
    )

    print(f"Client {client_id} : évaluation")
    print(f"Loss : {loss:.4f}")
    print(f"Accuracy : {accuracy:.2%}")

    # Préparation des résultats de l'évaluation.
    metrics = MetricRecord({
        "eval-loss": loss,
        "eval-accuracy": accuracy,
        "num-examples": len(testloader.dataset)
    })

    # Contrairement à l'entraînement, nous ne renvoyons
    # pas les paramètres du modèle, car l'évaluation
    # ne les modifie pas.
    content = RecordDict({
        "metrics": metrics
    })

    # Envoi des résultats au serveur.
    return Message(
        content=content,
        reply_to=msg
    )