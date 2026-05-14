"""Registre des sub-agents disponibles.

L'``AgentRegistry`` est consommé par le dispatcher pour savoir quels
agents existent. Il garantit qu'il y a toujours au minimum un agent
``default`` — utilisé comme fallback si le dispatcher échoue ou si aucun
agent ne convient.
"""

from __future__ import annotations

from jarvis.orchestrator.agents.base import SubAgent
from jarvis.platform.errors import JarvisError


class AgentNotFound(JarvisError):
    """Agent inconnu dans le registre."""


class AgentRegistry:
    """Registre simple : nom → SubAgent."""

    DEFAULT_AGENT_NAME = "default"

    def __init__(self) -> None:
        self._agents: dict[str, SubAgent] = {}

    def register(self, agent: SubAgent, *, replace: bool = False) -> None:
        name = agent.name
        if not replace and name in self._agents:
            raise ValueError(
                f"Agent '{name}' déjà enregistré. Passer replace=True pour écraser."
            )
        self._agents[name] = agent

    def register_many(
        self, agents: list[SubAgent], *, replace: bool = False
    ) -> None:
        for a in agents:
            self.register(a, replace=replace)

    def get(self, name: str) -> SubAgent:
        if name not in self._agents:
            raise AgentNotFound(
                f"Agent inconnu : {name}",
                context={"name": name, "available": sorted(self._agents.keys())},
            )
        return self._agents[name]

    def has(self, name: str) -> bool:
        return name in self._agents

    def names(self) -> list[str]:
        return sorted(self._agents.keys())

    def list_specs(self) -> list[dict]:
        """Specs sous forme JSON-safe pour le dispatcher."""
        return [a.spec.to_dispatcher_dict() for a in self._agents.values()]

    def __len__(self) -> int:
        return len(self._agents)

    def get_default(self) -> SubAgent:
        """Retourne l'agent par défaut. Raise si non enregistré."""
        if self.DEFAULT_AGENT_NAME not in self._agents:
            raise AgentNotFound(
                f"Aucun agent '{self.DEFAULT_AGENT_NAME}' enregistré. "
                "Le bootstrap doit toujours en fournir un."
            )
        return self._agents[self.DEFAULT_AGENT_NAME]
