# Importation du module Neural Networks de PyTorch.
# Ce module contient les composants nécessaires
# pour construire des réseaux de neurones.
import torch.nn as nn


# Déclaration de notre réseau de neurones.
#
# Net hérite de nn.Module, la classe de base
# des modèles de réseaux de neurones PyTorch.
class Net(nn.Module):

    # Constructeur : exécuté lors de la création du modèle.
    def __init__(self):

        # Initialisation de la classe parente nn.Module.
        # Cela permet notamment à PyTorch de gérer
        # automatiquement les paramètres du réseau.
        super().__init__()

        # nn.Sequential permet d'enchaîner plusieurs couches.
        # La sortie d'une couche devient l'entrée de la suivante.
        self.layers = nn.Sequential(

            # Première couche entièrement connectée.
            #
            # 4 entrées : les 4 caractéristiques de data.py.
            # 16 sorties : les 16 neurones de la couche cachée.
            #
            # Cette couche possède des poids et des biais
            # qui seront ajustés pendant l'entraînement.
            nn.Linear(4, 16),

            # Fonction d'activation ReLU.
            #
            # Si x est négatif, elle retourne 0.
            # Sinon, elle retourne x.
            #
            # Elle permet au réseau d'apprendre
            # des relations non linéaires.
            nn.ReLU(),

            # Couche de sortie.
            #
            # 16 entrées : sorties de la couche précédente.
            # 2 sorties : les scores des classes 0 et 1.
            #
            # Ces scores sont appelés logits.
            nn.Linear(16, 2)
        )

    # La méthode forward définit le passage
    # des données à travers le réseau.
    #
    # x représente les observations reçues en entrée.
    def forward(self, x):

        # Les données traversent successivement
        # toutes les couches du réseau.
        #
        # On retourne les scores de classification.
        return self.layers(x)