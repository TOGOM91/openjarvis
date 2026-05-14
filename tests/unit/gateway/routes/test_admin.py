"""Tests des routes admin (/health, /sessions)."""

from __future__ import annotations


class TestHealth:
    async def test_health_ok(self, client) -> None:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"  # ScriptedLLMClient.health_check() retourne True
        assert data["tools_count"] >= 2
        assert data["llm_available"] is True


class TestSessions:
    async def test_list_empty(self, client) -> None:
        resp = await client.get("/sessions")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sessions"] == []

    async def test_lists_created_sessions(
        self, client, mock_app_state
    ) -> None:
        mock_app_state.sessions.get_or_create("s1")
        mock_app_state.sessions.get_or_create("s2")
        resp = await client.get("/sessions")
        data = resp.json()
        ids = {s["session_id"] for s in data["sessions"]}
        assert {"s1", "s2"}.issubset(ids)

    async def test_session_info_contains_scopes(
        self, client, mock_app_state
    ) -> None:
        mock_app_state.sessions.get_or_create("s1")
        resp = await client.get("/sessions")
        data = resp.json()
        s1 = next(s for s in data["sessions"] if s["session_id"] == "s1")
        assert s1["role"] == "default"
        assert "fs.read" in s1["active_scopes"]
