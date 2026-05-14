"""Tests d'intégration de la route WebSocket /chat/stream.

On utilise ``starlette.testclient.TestClient`` qui supporte les WS en mode
synchrone. C'est suffisant pour ces tests d'API.
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from jarvis.cognition.router import TaskType
from jarvis.gateway.app import create_app


@pytest.fixture
def sync_client(mock_app_state):
    """TestClient synchrone — supporte WS contrairement à httpx async."""
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


class TestStreamNominal:
    def test_simple_completed_stream(self, sync_client, scripted_client) -> None:
        # Plan
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "listing",
                "steps": [
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"}
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        events: list[dict] = []
        with sync_client.websocket_connect("/chat/stream?intent=test") as ws:
            try:
                while True:
                    msg = ws.receive_json()
                    events.append(msg)
                    if msg["type"] == "done":
                        break
            except Exception:
                pass

        types = [e["type"] for e in events]
        # On doit avoir au minimum cycle_started, plan_produced, step_*, verification, done
        assert "cycle_started" in types
        assert "plan_produced" in types
        assert "step_started" in types
        assert "step_completed" in types
        assert "verification" in types
        assert "done" in types

        done = events[-1]
        assert done["status"] == "completed"

    def test_events_carry_session_id(self, sync_client, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": False, "score": 0.1, "rationale": "no"},
        )
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r2", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": False, "score": 0.1, "rationale": "no"},
        )

        events: list[dict] = []
        with sync_client.websocket_connect(
            "/chat/stream?intent=x&session_id=my-sess&max_iterations=2"
        ) as ws:
            while True:
                msg = ws.receive_json()
                events.append(msg)
                if msg["type"] == "done":
                    break

        # Tous les events de cette session
        for e in events:
            assert e["session_id"] == "my-sess"


class TestStreamConfirmation:
    def test_dangerous_tool_emits_confirmation_and_done(
        self, sync_client, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "ecrire",
                "steps": [
                    {"tool": "fake_save", "arguments": {"path": "x", "content": "y"}, "rationale": "r"}
                ],
            },
        )

        events: list[dict] = []
        with sync_client.websocket_connect(
            "/chat/stream?intent=écris"
        ) as ws:
            while True:
                msg = ws.receive_json()
                events.append(msg)
                if msg["type"] == "done":
                    break

        types = [e["type"] for e in events]
        assert "confirmation_required" in types
        assert "done" in types
        done = events[-1]
        assert done["status"] == "confirmation_required"
        assert done["resume_token"] is not None
        # Aucun step_completed (le graphe s'arrête avant act)
        assert "step_completed" not in types


class TestStreamMultiStep:
    def test_step_index_increments(self, sync_client, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "trois lectures",
                "steps": [
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"},
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"},
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"},
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        events: list[dict] = []
        with sync_client.websocket_connect("/chat/stream?intent=triple") as ws:
            while True:
                msg = ws.receive_json()
                events.append(msg)
                if msg["type"] == "done":
                    break

        step_started = [e for e in events if e["type"] == "step_started"]
        assert len(step_started) == 3
        assert [e["index"] for e in step_started] == [0, 1, 2]
