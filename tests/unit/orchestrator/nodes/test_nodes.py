"""Tests unitaires des nœuds (isolement total, avec fakes)."""

from __future__ import annotations

import pytest

from jarvis.capabilities.memory.base import MemoryRecord
from jarvis.cognition.router import TaskType
from jarvis.orchestrator.nodes.act import act_node, _summarize_result
from jarvis.orchestrator.nodes.perceive import perceive_node
from jarvis.orchestrator.nodes.plan import plan_node
from jarvis.orchestrator.nodes.remember import remember_node
from jarvis.orchestrator.nodes.validate import validate_node
from jarvis.orchestrator.nodes.verify import verify_node
from jarvis.orchestrator.state import (
    AgentState,
    ConfirmationRequest,
    PlanStep,
    Verification,
)


# ---------------------------------------------------------------------------
# perceive
# ---------------------------------------------------------------------------


class TestPerceiveNode:
    async def test_loads_memory_context(self, deps) -> None:
        # Pré-charge la mémoire avec un contenu qui matche la query en substring
        await deps.memory.write(
            MemoryRecord(content="préférée: Python", tags=["pref"], session_id="test")
        )
        state = AgentState(intent="préférée", session_id="test")
        patch = await perceive_node(state, deps)
        assert "memory_context" in patch
        assert len(patch["memory_context"]) == 1
        assert "Python" in patch["memory_context"][0]["content"]
        assert "observations" in patch

    async def test_empty_memory_returns_empty_context(self, deps) -> None:
        state = AgentState(intent="x", session_id="test")
        patch = await perceive_node(state, deps)
        assert patch["memory_context"] == []

    async def test_no_memory_in_deps_skips_silently(
        self, registry, router, session
    ) -> None:
        from jarvis.orchestrator.deps import Deps
        deps = Deps(registry=registry, router=router, memory=None, session=session)
        state = AgentState(intent="x", session_id="test")
        patch = await perceive_node(state, deps)
        assert patch == {}


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


class TestPlanNode:
    async def test_produces_plan_from_valid_json(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lire un fichier",
                "steps": [
                    {
                        "tool": "fake_read",
                        "arguments": {"path": "x.txt"},
                        "rationale": "lecture demandée",
                    }
                ],
            },
        )
        state = AgentState(intent="lis x.txt", session_id="test")
        patch = await plan_node(state, deps)
        assert "plan" in patch
        assert len(patch["plan"]) == 1
        assert patch["plan"][0].tool == "fake_read"
        assert patch["plan"][0].arguments == {"path": "x.txt"}
        assert patch["current_step"] == 0

    async def test_invalid_json_produces_error(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue(TaskType.PLANNING, "this is not json")
        state = AgentState(intent="x", session_id="test")
        patch = await plan_node(state, deps)
        assert "errors" in patch
        assert "plan" not in patch
        assert patch["errors"][0].node == "plan"

    async def test_empty_steps_produces_empty_plan(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING, {"reasoning": "rien à faire", "steps": []}
        )
        state = AgentState(intent="x", session_id="test")
        patch = await plan_node(state, deps)
        assert patch["plan"] == []

    async def test_replan_injects_previous_verification(
        self, deps, scripted_client
    ) -> None:
        """Le prompt de replan doit contenir le feedback du critic."""
        scripted_client.queue_json(
            TaskType.PLANNING, {"reasoning": "v2", "steps": []}
        )
        state = AgentState(
            intent="x",
            session_id="test",
            iteration=1,
            verification=Verification(
                is_satisfactory=False, score=0.3, rationale="loupé",
                suggested_next="essaie autre chose",
            ),
        )
        await plan_node(state, deps)
        # Vérifie que le prompt utilisateur contient le feedback
        last_call = scripted_client.calls[-1]
        user_content = last_call["messages"][-1].content
        assert "Tentative précédente" in user_content
        assert "loupé" in user_content

    async def test_skips_steps_with_missing_tool_name(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "...",
                "steps": [
                    {"arguments": {}},  # pas de tool
                    {"tool": "fake_read", "arguments": {"path": "x"}},
                ],
            },
        )
        state = AgentState(intent="x", session_id="test")
        patch = await plan_node(state, deps)
        assert len(patch["plan"]) == 1
        assert patch["plan"][0].tool == "fake_read"


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


class TestValidateNode:
    async def test_safe_tool_passes(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_read", arguments={"path": "x"})],
        )
        patch = await validate_node(state, deps)
        # Pas de confirmation_pending, pas de done
        assert patch.get("confirmation_pending") is None
        assert not patch.get("done")

    async def test_dangerous_tool_requires_confirmation(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_write", arguments={"path": "x", "content": "y"})],
        )
        patch = await validate_node(state, deps)
        assert patch["confirmation_pending"] is not None
        assert patch["confirmation_pending"].tool == "fake_write"
        assert patch["confirmation_decision"] == "pending"

    async def test_unknown_tool_marks_done_with_error(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="ghost", arguments={})],
        )
        patch = await validate_node(state, deps)
        assert patch["done"] is True
        assert any(e.node == "validate" for e in patch["errors"])

    async def test_acceptance_clears_pending(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_write", arguments={"path": "x", "content": "y"})],
            confirmation_decision="accepted",
        )
        patch = await validate_node(state, deps)
        assert patch.get("confirmation_pending") is None
        assert patch.get("confirmation_decision") is None

    async def test_rejection_marks_done_with_answer(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_write", arguments={"path": "x", "content": "y"})],
            confirmation_decision="rejected",
        )
        patch = await validate_node(state, deps)
        assert patch["done"] is True
        assert "refusée" in patch["final_answer"].lower()


# ---------------------------------------------------------------------------
# act
# ---------------------------------------------------------------------------


class TestActNode:
    async def test_executes_step_and_advances(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_read", arguments={"path": "x"})],
        )
        patch = await act_node(state, deps)
        assert patch["current_step"] == 1
        assert len(patch["action_results"]) == 1
        assert patch["action_results"][0].success
        assert "contenu de x" in patch["action_results"][0].summary

    async def test_failing_tool_records_failure(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            plan=[PlanStep(tool="fake_failing", arguments={"message": "test"})],
        )
        patch = await act_node(state, deps)
        assert patch["current_step"] == 1
        assert not patch["action_results"][0].success
        assert "TestFailure" in patch["action_results"][0].error_type


class TestSummarizeResult:
    def test_str(self) -> None:
        assert _summarize_result("hello") == "hello"

    def test_str_truncated(self) -> None:
        s = _summarize_result("x" * 500, max_chars=10)
        assert len(s) <= 11  # 10 + ellipsis

    def test_list(self) -> None:
        assert _summarize_result([1, 2, 3]) == "liste de 3 éléments"

    def test_dict(self) -> None:
        s = _summarize_result({"a": 1, "b": 2})
        assert "a" in s and "b" in s

    def test_none(self) -> None:
        assert _summarize_result(None) == ""


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


class TestVerifyNode:
    async def test_satisfactory(self, deps, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.CRITIC,
            {
                "is_satisfactory": True,
                "score": 0.9,
                "rationale": "bien fait",
                "suggested_next": None,
            },
        )
        state = AgentState(intent="x", session_id="test")
        patch = await verify_node(state, deps)
        v = patch["verification"]
        assert v.is_satisfactory
        assert v.score == 0.9

    async def test_unsatisfactory(self, deps, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.CRITIC,
            {
                "is_satisfactory": False,
                "score": 0.2,
                "rationale": "loupé",
                "suggested_next": "essaie autre chose",
            },
        )
        state = AgentState(intent="x", session_id="test")
        patch = await verify_node(state, deps)
        v = patch["verification"]
        assert not v.is_satisfactory
        assert v.suggested_next == "essaie autre chose"

    async def test_invalid_json_fallback_conservative(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue(TaskType.CRITIC, "not json")
        state = AgentState(intent="x", session_id="test")
        patch = await verify_node(state, deps)
        v = patch["verification"]
        assert not v.is_satisfactory
        assert v.score == 0.5  # fallback conservateur
        assert "errors" in patch

    async def test_score_clamped(self, deps, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 5.0, "rationale": "ok"},
        )
        state = AgentState(intent="x", session_id="test")
        patch = await verify_node(state, deps)
        assert patch["verification"].score == 1.0


# ---------------------------------------------------------------------------
# remember
# ---------------------------------------------------------------------------


class TestRememberNode:
    async def test_writes_summary_when_satisfactory(self, deps) -> None:
        from jarvis.orchestrator.state import ActionRecord

        state = AgentState(
            intent="lis x",
            session_id="test",
            action_results=[
                ActionRecord(
                    step_id="s1", tool="fake_read", success=True, summary="ok"
                )
            ],
            verification=Verification(
                is_satisfactory=True, score=0.85, rationale="OK"
            ),
        )
        await remember_node(state, deps)
        assert await deps.memory.count() == 1

    async def test_skips_when_not_satisfactory(self, deps) -> None:
        state = AgentState(
            intent="x",
            session_id="test",
            verification=Verification(
                is_satisfactory=False, score=0.2, rationale="loupé"
            ),
        )
        await remember_node(state, deps)
        assert await deps.memory.count() == 0

    async def test_no_memory_skips_silently(
        self, registry, router, session
    ) -> None:
        from jarvis.orchestrator.deps import Deps
        deps = Deps(registry=registry, router=router, memory=None, session=session)
        state = AgentState(
            intent="x",
            session_id="test",
            verification=Verification(is_satisfactory=True, score=0.9, rationale="ok"),
        )
        patch = await remember_node(state, deps)
        assert patch == {}
