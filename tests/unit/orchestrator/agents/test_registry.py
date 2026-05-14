"""Tests de AgentRegistry."""

from __future__ import annotations

import pytest

from jarvis.orchestrator.agents.base import AgentSpec, SubAgent
from jarvis.orchestrator.agents.default import DefaultAgent
from jarvis.orchestrator.agents.registry import AgentNotFound, AgentRegistry


class _DummyAgent(SubAgent):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def spec(self) -> AgentSpec:
        return AgentSpec(name=self._name, description="dummy")

    def build_graph(self, parent_deps):
        return None


class TestRegister:
    def test_basic_register(self) -> None:
        reg = AgentRegistry()
        agent = _DummyAgent("test")
        reg.register(agent)
        assert reg.has("test")
        assert reg.get("test") is agent

    def test_duplicate_register_raises(self) -> None:
        reg = AgentRegistry()
        reg.register(_DummyAgent("test"))
        with pytest.raises(ValueError):
            reg.register(_DummyAgent("test"))

    def test_register_replace(self) -> None:
        reg = AgentRegistry()
        first = _DummyAgent("test")
        reg.register(first)
        second = _DummyAgent("test")
        reg.register(second, replace=True)
        assert reg.get("test") is second

    def test_register_many(self) -> None:
        reg = AgentRegistry()
        reg.register_many([_DummyAgent("a"), _DummyAgent("b")])
        assert sorted(reg.names()) == ["a", "b"]


class TestGet:
    def test_get_unknown_raises(self) -> None:
        reg = AgentRegistry()
        with pytest.raises(AgentNotFound):
            reg.get("ghost")

    def test_names(self) -> None:
        reg = AgentRegistry()
        reg.register(_DummyAgent("b"))
        reg.register(_DummyAgent("a"))
        assert reg.names() == ["a", "b"]


class TestDefault:
    def test_default_missing_raises(self) -> None:
        reg = AgentRegistry()
        with pytest.raises(AgentNotFound):
            reg.get_default()

    def test_default_present(self) -> None:
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        d = reg.get_default()
        assert d.name == "default"


class TestSpecs:
    def test_list_specs_returns_json_safe(self) -> None:
        reg = AgentRegistry()
        reg.register(DefaultAgent())
        specs = reg.list_specs()
        assert len(specs) == 1
        # Doit être sérialisable JSON
        import json
        json.dumps(specs)


class TestLen:
    def test_empty(self) -> None:
        assert len(AgentRegistry()) == 0

    def test_count(self) -> None:
        reg = AgentRegistry()
        reg.register(_DummyAgent("a"))
        reg.register(_DummyAgent("b"))
        assert len(reg) == 2
