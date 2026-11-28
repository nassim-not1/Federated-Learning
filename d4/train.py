# Importation de PyTorch.
import torch

# Importation des composants des réseaux de neurones.
import torch.nn as nn


# ==================================================
# FONCTION 1 : ENTRAÎNEMENT LOCAL
# ==================================================

# model : modèle PyTorch à entraîner.
# trainloader : données locales d'entraînement.
# epochs : nombre de passages sur les données.
def train(model,trainloader,epochs=1,mu=0.0,learning_rate=0.01):

    # Fonction de perte de classification.
    criterion = nn.CrossEntropyLoss()

    # Vérification des hyperparamètres d'entraînement.
    if epochs <= 0 or learning_rate <= 0 or mu < 0:
        raise ValueError(
            "Hyperparamètres d'entraînement invalides."
        )

    # Création de l'optimiseur SGD.
    #
    # Le learning rate n'est plus une valeur fixe.
    # Il est transmis par le serveur au client,
    # puis par le client à cette fonction.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    # Activation du mode entraînement.
    model.train()

    # ==================================================
    # NOUVEAU : SAUVEGARDE DES PARAMÈTRES GLOBAUX
    # ==================================================

    # À ce stade, le modèle local contient encore
    # les paramètres reçus du serveur.
    #
    # clone() crée une copie indépendante du tenseur.
    # detach() détache cette copie du calcul des gradients.
    #
    # Ces paramètres resteront fixes pendant toutes
    # les epochs locales de ce round.
    global_params = [
        param.detach().clone()
        for param in model.parameters()
    ]

    # Parcours des epochs locales.
    for epoch in range(epochs):

        # Parcours des batches de données locales.
        for X, y in trainloader:

            # Réinitialisation des gradients.
            optimizer.zero_grad()

            # Prédictions du modèle.
            outputs = model(X)

            # Calcul de la perte de classification.
            loss = criterion(outputs, y)

            # ==========================================
            # NOUVEAU : PÉNALITÉ FEDPROX
            # ==========================================

            # Si mu = 0, aucune pénalité n'est ajoutée.
            # Nous retrouvons donc le comportement FedAvg.
            if mu > 0:

                proximal_term = 0.0

                # zip() associe chaque paramètre local
                # à son paramètre global correspondant.
                for local_param, global_param in zip(
                    model.parameters(),
                    global_params
                ):

                    # Calcul de la différence entre
                    # les paramètres locaux et globaux.
                    difference = local_param - global_param

                    # Somme des différences au carré.
                    # Cela mesure la distance quadratique
                    # entre les deux modèles.
                    proximal_term += difference.pow(2).sum()

                # Ajout de la pénalité à la perte initiale.
                #
                # Plus le modèle local s'éloigne du modèle
                # global, plus cette pénalité augmente.
                loss = loss + (mu / 2) * proximal_term

            # Calcul des gradients de la perte totale.
            loss.backward()

            # Actualisation des paramètres locaux.
            optimizer.step()

# ==================================================
# FONCTION 2 : ÉVALUATION DU MODÈLE
# ==================================================

# model : modèle à évaluer.
# testloader : données utilisées pour le test.
def evaluate(model, testloader):

    # Même fonction de perte que pendant l'entraînement.
    criterion = nn.CrossEntropyLoss()

    # Activation du mode évaluation.
    model.eval()

    # Variables permettant d'accumuler les résultats.
    total_loss = 0  # Somme des pertes
    correct = 0     # Nombre de prédictions correctes
    total = 0       # Nombre total d'observations

    # Désactivation du calcul des gradients.
    #
    # Pendant l'évaluation, nous ne voulons pas
    # entraîner ni modifier les paramètres du modèle.
    # Cela permet aussi d'économiser de la mémoire.
    with torch.no_grad():

        # Parcours des données de test par batches.
        for X, y in testloader:

            # Calcul des scores de classification.
            outputs = model(X)

            # Calcul de la perte totale du batch.
            #
            # CrossEntropyLoss retourne une moyenne.
            # On la multiplie donc par le nombre
            # d'observations pour obtenir leur somme.
            total_loss += criterion(outputs, y).item() * y.size(0)

            # outputs.argmax(dim=1) sélectionne la classe
            # ayant le score le plus élevé.
            #
            # == y compare les classes prédites
            # aux véritables classes.
            #
            # sum() compte les prédictions correctes.
            # item() convertit le résultat en nombre Python.
            correct += (outputs.argmax(dim=1) == y).sum().item()

            # Accumulation du nombre d'observations traitées.
            total += y.size(0)

    # Retour de deux métriques :
    #
    # Loss moyenne = somme des pertes / nombre d'observations.
    # Accuracy = prédictions correctes / nombre d'observations.
    return total_loss / total, correct / total