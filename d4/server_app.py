from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from d4.federated.server import run_federated_learning


app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Point d'entrée du serveur Flower."""

    run_federated_learning(grid=grid, context=context)
