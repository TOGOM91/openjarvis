"""Router multi-modèle.

Le ``ModelRouter`` est l'interface unique consommée par tout le code de
cognition. Il sélectionne dynamiquement le modèle approprié pour chaque
type de tâche, avec fallback en cascade en cas d'indisponibilité.
"""

from jarvis.cognition.router.policies import (
    RoutingPolicy,
    TaskPolicy,
    TaskType,
)
from jarvis.cognition.router.model_router import (
    ModelRouter,
    RoutedResponse,
)

__all__ = [
    "TaskType",
    "TaskPolicy",
    "RoutingPolicy",
    "ModelRouter",
    "RoutedResponse",
]
