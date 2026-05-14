"""Interface des sub-agents spécialisés.

Un sub-agent est un *graphe LangGraph* spécialisé pour un domaine précis
(navigation web, édition de code, recherche d'infos…). Il est invocable
comme un nœud du graphe parent.

Conventions :
- Un sub-agent expose un nom, une description (lue par le dispatcher),
  et une factory qui produit son ``CompiledGraph`` à partir d'un ``Deps``
  parent.
- Le sub-agent reçoit un sous-ensemble du ``ToolRegistry`` parent — il ne
  voit que les tools dont il a besoin. C'est ce qui rend la spécialisation
  *structurelle* : un browser_agent ne peut pas accidentellement écrire un
  fichier parce qu'il n'a pas ce tool.
- Le sub-agent partage : memory, router LLM, audit, session de permissions.
- Le sub-agent retourne un ``AgentState`` final exploitable par le parent.

Pour ajouter un sub-agent :
1. Implémenter une classe qui hérite de ``SubAgent``.
2. L'enregistrer dans le ``AgentRegistry`` au bootstrap.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentSpec:
    """Métadonnées d'un sub-agent, lues par le dispatcher.

    Conçu pour être trivialement sérialisable JSON (le dispatcher passe ces
    infos au LLM en JSON).
    """

    name: str
    description: str
    # Mots-clés indicatifs — utilisés par le LLM dispatcher pour décider.
    # Pas de matching automatique côté code ; c'est juste de l'info pour
    # le prompt.
    keywords: list[str] = field(default_factory=list)
    # Scopes typiquement utilisés par cet agent — pour affichage user.
    typical_scopes: list[str] = field(default_factory=list)

    def to_dispatcher_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "keywords": list(self.keywords),
            "typical_scopes": list(self.typical_scopes),
        }


class SubAgent(ABC):
    """Interface d'un sub-agent.

    Une instance porte la spec et une factory qui construit le graphe
    compilé à partir d'un ``Deps`` parent (lequel sera filtré côté
    factory pour n'exposer que les tools pertinents).
    """

    @property
    @abstractmethod
    def spec(self) -> AgentSpec:
        """Métadonnées exposées au dispatcher."""

    @abstractmethod
    def build_graph(self, parent_deps: Any) -> Any:
        """Construit et retourne un ``CompiledGraph`` LangGraph prêt à
        invoquer. Le ``parent_deps`` contient les ressources globales
        (registry complet, router, memory…). Le sub-agent en dérive son
        propre ``Deps`` (registry filtré le plus souvent)."""

    @property
    def name(self) -> str:
        return self.spec.name
