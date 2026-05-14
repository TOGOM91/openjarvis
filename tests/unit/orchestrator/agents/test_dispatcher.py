"""Tests du dispatcher LLM."""

from __future__ import annotations

import pytest

from jarvis.cognition.router import TaskType
from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.agents.default import DefaultAgent
from jarvis.orchestrator.agents.registry import AgentRegistry
from jarvis.orchestrator.dispatcher import DispatchResult, dispatch


class _NamedAgent(SubAgent):
    def __init__(self, name: str, description: str = "") -> None:
        self._name = name
        self._desc = description

    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(name=self._name, description=self._desc)

    def build_graph(self, parent_deps):
        return None


@pytest.fixture
def registry_two_agents() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(DefaultAgent())
    reg.register(_NamedAgent("browser", "agent web"))
    return reg


class TestSingleAgent:
    async def test_only_default_skips_llm(self, deps, scripted_client) -> None:
        """Si un seul agent (default), on ne fait PAS d'appel LLM."""
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        # On ne queue rien dans le scripted client — donc s'il était appelé,
        # ça lèverait. C'est notre assertion implicite.
        result = await dispatch("test intent", reg, deps.router)
        assert result.agent_name == "default"
        assert result.fallback_used is False
        assert scripted_client.calls == []


class TestDispatch:
    async def test_chooses_browser(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "browser", "reasoning": "intent web"},
        )
        result = await dispatch(
            "Va sur le site X", registry_two_agents, deps.router
        )
        assert result.agent_name == "browser"
        assert result.fallback_used is False
        assert "web" in result.reasoning.lower()

    async def test_chooses_default(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "default", "reasoning": "tâche généraliste"},
        )
        result = await dispatch(
            "Note que je préfère Python",
            registry_two_agents,
            deps.router,
        )
        assert result.agent_name == "default"
        assert result.fallback_used is False


class TestFallback:
    async def test_invalid_json_falls_back(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue(TaskType.PLANNING, "not json")
        result = await dispatch("intent", registry_two_agents, deps.router)
        assert result.agent_name == "default"
        assert result.fallback_used is True

    async def test_unknown_agent_falls_back(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "imaginary_agent", "reasoning": "nope"},
        )
        result = await dispatch("intent", registry_two_agents, deps.router)
        assert result.agent_name == "default"
        assert result.fallback_used is True

    async def test_missing_agent_field_falls_back(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "j'oublie le champ agent"},
        )
        result = await dispatch("intent", registry_two_agents, deps.router)
        assert result.agent_name == "default"
        assert result.fallback_used is True

    async def test_array_response_falls_back(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            ["pas un dict"],
        )
        result = await dispatch("intent", registry_two_agents, deps.router)
        assert result.agent_name == "default"
        assert result.fallback_used is True


class TestPromptIncludesAgents:
    async def test_specs_in_user_prompt(
        self, deps, scripted_client, registry_two_agents
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"agent": "default", "reasoning": "x"},
        )
        await dispatch("intent", registry_two_agents, deps.router)
        # Vérifie que le prompt user contient bien les agents
        last = scripted_client.calls[-1]
        user_msg = last["messages"][-1].content
        assert "browser" in user_msg
        assert "default" in user_msg
