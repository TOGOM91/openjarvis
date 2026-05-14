"""Sub-agent par défaut : graphe complet actuel sans restriction de tools.

C'est le fallback quand le dispatcher ne détecte pas de domaine spécialisé
ou échoue. Voit tous les tools enregistrés (le ``ToolRegistry`` parent).

Du point de vue du parent, ``DefaultAgent`` est interchangeable avec
n'importe quel autre sub-agent — c'est ce qui rend l'architecture
rétro-compatible.
"""

from __future__ import annotations

from typing import Any

from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.graph import build_graph


class DefaultAgent(SubAgent):
    """Agent généraliste, voit tous les tools. Comportement historique."""

    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(
            name="default",
            description=(
                "Agent généraliste. À utiliser pour toute tâche qui ne tombe "
                "pas clairement dans un domaine spécialisé : tâches multi-domaines, "
                "questions générales, raisonnement, mémorisation, manipulation "
                "de fichiers, exécution shell, etc."
            ),
            keywords=["général", "fichier", "filesystem", "shell", "memo", "note"],
            typical_scopes=["fs.read", "fs.write", "memory.read", "memory.write"],
        )

    def build_graph(self, parent_deps: Deps) -> Any:
        # Pas de filtrage : on réutilise le Deps tel quel.
        return build_graph(parent_deps)
