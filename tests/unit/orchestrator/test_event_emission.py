"""Tests d'intégration de l'émission d'events pendant un cycle de graphe."""

from __future__ import annotations

import asyncio

import pytest

from jarvis.cognition.router import TaskType
from jarvis.orchestrator.event_bus import EventBus
from jarvis.orchestrator.events import (
    ConfirmationRequiredEvent,
    PlanProducedEvent,
    StepCompletedEvent,
    StepStartedEvent,
    VerificationEvent,
)
from jarvis.orchestrator.graph import build_graph
from jarvis.orchestrator.state import AgentState


async def _collect_events(bus: EventBus) -> list:
    events: list = []
    async for ev in bus:
        events.append(ev)
    return events


class TestNominalEmission:
    async def test_plan_step_verify_emitted(
        self, deps, scripted_client
    ) -> None:
        """Cycle simple : on doit voir plan_produced → step_started → step_completed → verification."""
        # Plan
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lecture",
                "steps": [
                    {"tool": "fake_read", "arguments": {"path": "x"}, "rationale": "r"}
                ],
            },
        )
        # Critic OK
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        bus = EventBus()
        from jarvis.orchestrator.deps import Deps
        deps_with_bus = Deps(
            registry=deps.registry,
            router=deps.router,
            memory=deps.memory,
            session=deps.session,
            settings=deps.settings,
            event_bus=bus,
        )
        graph = build_graph(deps_with_bus)

        async def run_and_close() -> None:
            await graph.ainvoke(
                AgentState(intent="lis x", session_id="test")
            )
            await bus.close()

        collector = asyncio.create_task(_collect_events(bus))
        await run_and_close()
        events = await collector

        # Au minimum on doit avoir : plan, step_started, step_completed, verification
        types = [type(e) for e in events]
        assert PlanProducedEvent in types
        assert StepStartedEvent in types
        assert StepCompletedEvent in types
        assert VerificationEvent in types

        # Vérifie l'ordonnancement : plan AVANT step, step AVANT verify
        idx_plan = next(i for i, e in enumerate(events) if isinstance(e, PlanProducedEvent))
        idx_step = next(i for i, e in enumerate(events) if isinstance(e, StepStartedEvent))
        idx_verify = next(i for i, e in enumerate(events) if isinstance(e, VerificationEvent))
        assert idx_plan < idx_step < idx_verify


class TestReplanEmission:
    async def test_two_plan_events_when_replanning(
        self, deps, scripted_client
    ) -> None:
        # Plan 1 — critic insatisfait
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "1", "steps": [
                {"tool": "fake_read", "arguments": {"path": "a"}, "rationale": "r"}
            ]},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": False, "score": 0.2, "rationale": "non"},
        )
        # Plan 2 — critic OK
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "2", "steps": [
                {"tool": "fake_read", "arguments": {"path": "b"}, "rationale": "r"}
            ]},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        bus = EventBus()
        from jarvis.orchestrator.deps import Deps
        deps_with_bus = Deps(
            registry=deps.registry,
            router=deps.router,
            memory=deps.memory,
            session=deps.session,
            settings=deps.settings,
            event_bus=bus,
        )
        graph = build_graph(deps_with_bus)

        async def run_and_close() -> None:
            await graph.ainvoke(AgentState(intent="x", session_id="test"))
            await bus.close()

        collector = asyncio.create_task(_collect_events(bus))
        await run_and_close()
        events = await collector

        plan_events = [e for e in events if isinstance(e, PlanProducedEvent)]
        assert len(plan_events) == 2
        # Iteration croît
        assert plan_events[0].iteration == 0
        assert plan_events[1].iteration == 1


class TestConfirmationEmission:
    async def test_confirmation_required_emitted(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {"tool": "fake_write", "arguments": {"path": "x", "content": "y"}, "rationale": "r"}
                ],
            },
        )

        bus = EventBus()
        from jarvis.orchestrator.deps import Deps
        deps_with_bus = Deps(
            registry=deps.registry,
            router=deps.router,
            memory=deps.memory,
            session=deps.session,
            settings=deps.settings,
            event_bus=bus,
        )
        graph = build_graph(deps_with_bus)

        async def run_and_close() -> None:
            await graph.ainvoke(AgentState(intent="x", session_id="test"))
            await bus.close()

        collector = asyncio.create_task(_collect_events(bus))
        await run_and_close()
        events = await collector

        confs = [e for e in events if isinstance(e, ConfirmationRequiredEvent)]
        assert len(confs) == 1
        assert confs[0].tool == "fake_write"
        # Pas de step_completed (le graphe s'arrête avant act)
        steps = [e for e in events if isinstance(e, StepCompletedEvent)]
        assert steps == []


class TestNoBusNoEvents:
    async def test_no_bus_does_not_break(self, deps, scripted_client) -> None:
        """Sans event_bus dans Deps, le graphe doit fonctionner normalement."""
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
        graph = build_graph(deps)  # deps n'a pas d'event_bus
        final = await graph.ainvoke(AgentState(intent="x", session_id="test"))
        assert final["done"] is True
