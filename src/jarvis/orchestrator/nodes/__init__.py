"""Nœuds du graphe LangGraph de l'orchestrateur.

Chaque nœud est une fonction async ``(state, deps) → patch`` :
- ``state`` : le ``AgentState`` courant.
- ``deps`` : container d'injection (registry, router, memory_store, etc.).
- ``patch`` : dict partiel fusionné par LangGraph.

Cette signature uniforme rend chaque nœud testable en isolation, sans
dépendre du graphe global.
"""

from jarvis.orchestrator.nodes.act import act_node
from jarvis.orchestrator.nodes.perceive import perceive_node
from jarvis.orchestrator.nodes.plan import plan_node
from jarvis.orchestrator.nodes.remember import remember_node
from jarvis.orchestrator.nodes.validate import validate_node
from jarvis.orchestrator.nodes.verify import verify_node

__all__ = [
    "perceive_node",
    "plan_node",
    "validate_node",
    "act_node",
    "verify_node",
    "remember_node",
]
