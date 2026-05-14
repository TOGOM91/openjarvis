"""Tests de AgentState et types métier."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from jarvis.orchestrator.state import (
    ActionRecord,
    AgentState,
    ConfirmationRequest,
    ErrorRecord,
    Observation,
    PlanStep,
    Verification,
)


class TestPlanStep:
    def test_auto_id(self) -> None:
        s = PlanStep(tool="read_file")
        assert s.id.startswith("step_")
        assert s.arguments == {}

    def test_custom_fields(self) -> None:
        s = PlanStep(
            tool="read_file",
            arguments={"path": "x.txt"},
            rationale="pour lire",
        )
        assert s.arguments == {"path": "x.txt"}
        assert s.rationale == "pour lire"

    def test_rejects_unknown_field(self) -> None:
        with pytest.raises(ValidationError):
            PlanStep(tool="x", bogus=1)  # type: ignore[call-arg]


class TestObservation:
    def test_kind_validation(self) -> None:
        Observation(kind="memory", content="x")
        Observation(kind="fs", content="x")
        with pytest.raises(ValidationError):
            Observation(kind="invalid", content="x")  # type: ignore[arg-type]


class TestVerification:
    def test_score_bounds(self) -> None:
        Verification(is_satisfactory=True, score=0.0)
        Verification(is_satisfactory=True, score=1.0)
        with pytest.raises(ValidationError):
            Verification(is_satisfactory=True, score=1.5)


class TestAgentState:
    def test_minimal_construction(self) -> None:
        s = AgentState(intent="hi", session_id="s1")
        assert s.iteration == 0
        assert s.max_iterations == 5
        assert s.plan is None
        assert s.observations == []
        assert s.done is False

    def test_serialization_roundtrip(self) -> None:
        """Critique : LangGraph checkpoints le state en JSON.
        Doit roundtrip sans perte."""
        s = AgentState(
            intent="trouve mes notes",
            session_id="s1",
            plan=[PlanStep(tool="list_dir", arguments={"path": ""})],
            observations=[Observation(kind="fs", content="3 fichiers")],
            iteration=2,
        )
        encoded = s.model_dump_json()
        s2 = AgentState.model_validate_json(encoded)
        assert s2.intent == s.intent
        assert len(s2.plan) == 1
        assert s2.plan[0].tool == "list_dir"
        assert len(s2.observations) == 1

    def test_confirmation_request_serializable(self) -> None:
        req = ConfirmationRequest(
            step_id="step_1",
            tool="write_file",
            arguments={"path": "x", "content": "y"},
            reason="scope dangereux",
            required_scopes=["fs.write"],
        )
        roundtrip = ConfirmationRequest.model_validate_json(req.model_dump_json())
        assert roundtrip.tool == "write_file"


class TestErrorRecord:
    def test_basic(self) -> None:
        e = ErrorRecord(node="plan", type="PlanningError", message="oops")
        assert e.created_at > 0
        assert e.context == {}


class TestActionRecord:
    def test_success_record(self) -> None:
        a = ActionRecord(
            step_id="s1",
            tool="read_file",
            success=True,
            summary="lu 1024 octets",
            duration_s=0.05,
        )
        assert a.success
        assert a.error == ""

    def test_failure_record(self) -> None:
        a = ActionRecord(
            step_id="s1",
            tool="write_file",
            success=False,
            error="permission denied",
            error_type="PermissionDenied",
        )
        assert not a.success
