import torch
from torch.utils.data import TensorDataset, DataLoader


# non_iid permet de choisir le type de distribution :
# False : données IID.
# True  : données non-IID.
def load_data( client_id,   num_samples=200,   non_iid=False,batch_size=32, non_iid_ratio=0.9,  seed=42):

    # Générateur reproductible propre à chaque client.
    # Vérification des paramètres reçus.
    # On évite les configurations invalides.
    if num_samples <= 0 or batch_size <= 0:
        raise ValueError(
            "num_samples et batch_size doivent être positifs."
        )

    # La classe dominante doit représenter
    # entre 50 % et 100 % des observations.
    if not 0.5 <= non_iid_ratio <= 1.0:
        raise ValueError(
            "non_iid_ratio doit être compris entre 0.5 et 1.0."
        )

    # La graine de base est désormais configurable.
    # L'identifiant permet toujours de générer
    # des observations différentes pour chaque client.
    generator = torch.Generator().manual_seed(
        seed + client_id
    )
    # Génération des observations :
    # 4 caractéristiques pour chaque observation.
    X = torch.randn(num_samples, 4, generator=generator)

    # Attribution des classes selon la somme
    # des caractéristiques de chaque observation.
    y = (X.sum(dim=1) > 0).long()

    # ==================================================
    # SIMULATION NON-IID
    # ==================================================

    if non_iid:

        # L'opérateur modulo (%) retourne le reste
        # de la division entière.
        #
        # Client 0 : classe dominante = 0.
        # Client 1 : classe dominante = 1.
        dominant_class = client_id % 2

        # Calcul du nombre d'observations de la classe dominante
        # en utilisant le ratio reçu depuis la configuration.
        dominant_count = int(num_samples * non_iid_ratio)

        # Nombre d'observations de la classe minoritaire.
        # Pour 200 observations : 20.
        minority_count = num_samples - dominant_count

        # Construction des étiquettes cibles.
        # On définit la distribution que l'on souhaite obtenir.
        target = torch.tensor(
            [dominant_class] * dominant_count
            + [1 - dominant_class] * minority_count,
            dtype=torch.long
        )

        # Mélange aléatoire et reproductible
        # des étiquettes cibles.
        indices = torch.randperm(
            num_samples,
            generator=generator
        )

        target = target[indices]

        # Identification des observations dont la classe
        # actuelle ne correspond pas à la classe cible.
        mask = y != target

        # Inversion du signe des caractéristiques
        # des observations sélectionnées.
        #
        # Cela inverse le signe de leur somme,
        # donc leur classe, tout en conservant
        # notre règle de classification initiale.
        X[mask] = -X[mask]

        # Recalcul des classes après modification.
        y = (X.sum(dim=1) > 0).long()

    # ==================================================
    # VÉRIFICATION DE LA DISTRIBUTION
    # ==================================================

    print(f"Partition {client_id} : non-IID = {non_iid}")
    print(f"Classe 0 : {(y == 0).sum().item()}")
    print(f"Classe 1 : {(y == 1).sum().item()}")

    # Association des observations avec leurs étiquettes.
    dataset = TensorDataset(X, y)

    # Création du DataLoader avec une taille
    # de batch désormais configurable.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )