# sys permet de récupérer les arguments
# transmis depuis le terminal.
import sys

# Importation des composants de notre projet.
from d4.model import Net
from d4.data import load_data
from d4.train import evaluate
from d4.checkpoint import load_global_model


# Vérification qu'un chemin a été fourni.
if len(sys.argv) != 2:
    raise SystemExit(
        "Utilisation : python test_checkpoint.py chemin_du_modele"
    )

# Récupération du chemin du fichier .pth.
filepath = sys.argv[1]

# Création d'une instance du même réseau de neurones.
# Ses paramètres sont initialement aléatoires.
model = Net()

# Remplacement des paramètres aléatoires
# par les paramètres globaux sauvegardés.
model, checkpoint = load_global_model(
    model,
    filepath
)

# Récupération de la configuration originale.
config = checkpoint["config"]

# Reconstitution du même jeu de test global
# que celui utilisé dans server_app.py.
testloader = load_data(
    client_id=100000,
    num_samples=config["test-num-samples"],
    non_iid=False,
    batch_size=config["test-batch-size"],
    seed=config["test-seed"]
)

# Évaluation du modèle rechargé.
# Aucun entraînement n'est effectué.
loss, accuracy = evaluate(model, testloader)

# Affichage des informations de l'expérience.
print("\n===== CHECKPOINT TEST =====")

print(f"Run ID : {checkpoint['run_id']}")
print(f"Stratégie : {config['strategy']}")
print(f"Accuracy : {accuracy:.2%}")
print(f"Loss : {loss:.4f}")

print("===========================\n")