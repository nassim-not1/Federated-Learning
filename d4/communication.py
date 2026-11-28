"""Compatibilité d'import avec le monitoring historique ``d4.communication``."""

from d4.monitoring.communication import (
    CommunicationMonitor,
    MonitoredFedAvg,
    MonitoredFedProx,
)

__all__ = ["CommunicationMonitor", "MonitoredFedAvg", "MonitoredFedProx"]
