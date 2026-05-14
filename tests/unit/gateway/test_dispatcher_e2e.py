"""Tests d'intégration HTTP : POST /chat avec use_dispatcher=True."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from jarvis.cognition.router import TaskType
from jarvis.gateway.app import create_app


@pytest.fixture
def sync_local(mock_app_state):
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


class TestDispatcherViaHTTP:
    def test_legacy_chat_unchanged(self, sync_local, scripted_client) -> None:
        """Sans use_dispatcher, le comportement est celui d'étape 10."""
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": [
                {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"}
            ]},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )
        r = sync_local.post("/chat", json={"intent": "liste"})
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "completed"

    def test_chat_with_dispatcher_uses_default(
        self, sync_local, scripted_client, mock_app_state
    ) -> None:
        """Avec use_dispatcher=True et un seul agent (default), le LLM
        dispatcher n'est PAS appelé — fast path."""
        # mock_app_state n'a que default → pas d'appel LLM dispatcher
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "r", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )
        r = sync_local.post(
            "/chat",
            json={"intent": "x", "use_dispatcher": True},
        )
        assert r.status_code == 200
        # Le dispatcher choisit default automatiquement


class TestListAgents:
    def test_get_agents_returns_registered(self, sync_local) -> None:
        r = sync_local.get("/agents")
        assert r.status_code == 200
        agents = r.json()["agents"]
        names = {a["name"] for a in agents}
        assert "default" in names
