"""Tests d'intégration du MetaGraph (dispatcher + sub-agent)."""

from __future__ import annotations

import pytest

from jarvis.cognition.router import TaskType
from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.agents.default import DefaultAgent
from jarvis.orchestrator.agents.registry import AgentRegistry
from jarvis.orchestrator.meta_graph import MetaGraph, build_meta_graph
from jarvis.orchestrator.state import AgentState


@pytest.fixture
def registry_with_default() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(DefaultAgent())
    return reg


# ---------------------------------------------------------------------------
# Cas mono-agent : pas de LLM dispatcher
# ---------------------------------------------------------------------------


class TestMonoAgent:
    async def test_single_default_routes_directly(
        self, deps, scripted_client, registry_with_default
    ) -> None:
        # Pas de queue pour le dispatcher : 1 seul agent → skip LLM
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": [
                {"tool": "fake_read", "arguments": {"path": "x"}, "rationale": "r"}
            ]},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )
        meta = build_meta_graph(deps, registry_with_default)
        final = await meta.ainvoke(
            AgentState(intent="lis x", session_id="test")
        )
        assert final["done"] is True
        assert final["dispatcher_meta"]["agent"] == "default"
        assert final["dispatcher_meta"]["fallback_used"] is False


# ---------------------------------------------------------------------------
# Cas multi-agent : dispatcher choisit
# ---------------------------------------------------------------------------


class _CountingAgent(SubAgent):
    """Agent qui compte combien de fois son build_graph est appelé."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.build_count = 0

    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(name=self._name, description=f"agent {self._name}")

    def build_graph(self, parent_deps):
        self.build_count += 1
        # On retourne le graphe default tel quel pour pouvoir exécuter
        from jarvis.orchestrator.graph import build_graph
        return build_graph(parent_deps)


class TestMultiAgent:
    async def test_dispatcher_chooses_default(
        self, deps, scripted_client
    ) -> None:
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        custom = _CountingAgent("custom")
        reg.register(custom)

        # Dispatcher choisit default
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "default", "reasoning": "généraliste"},
        )
        # Plan + critic pour le sub-agent default
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": [
                {"tool": "fake_read", "arguments": {"path": "x"}, "rationale": "r"}
            ]},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        meta = build_meta_graph(deps, reg)
        final = await meta.ainvoke(
            AgentState(intent="lis x", session_id="test")
        )

        assert final["dispatcher_meta"]["agent"] == "default"
        assert custom.build_count == 0  # custom n'a pas été invoqué

    async def test_dispatcher_chooses_custom(
        self, deps, scripted_client
    ) -> None:
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        custom = _CountingAgent("custom")
        reg.register(custom)

        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "custom", "reasoning": "match"},
        )
        # Plan + critic pour le sub-agent custom (qui exécute le graphe default)
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        meta = build_meta_graph(deps, reg)
        final = await meta.ainvoke(
            AgentState(intent="x", session_id="test")
        )

        assert final["dispatcher_meta"]["agent"] == "custom"
        assert custom.build_count == 1


# ---------------------------------------------------------------------------
# Fallback : dispatcher renvoie agent inconnu → default est utilisé
# ---------------------------------------------------------------------------


class TestFallback:
    async def test_unknown_agent_falls_back_to_default(
        self, deps, scripted_client
    ) -> None:
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        reg.register(_CountingAgent("custom"))

        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "imaginary", "reasoning": "..."},
        )
        # default est invoqué
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        meta = build_meta_graph(deps, reg)
        final = await meta.ainvoke(
            AgentState(intent="x", session_id="test")
        )
        assert final["dispatcher_meta"]["agent"] == "default"
        assert final["dispatcher_meta"]["fallback_used"] is True
