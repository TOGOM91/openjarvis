"""Tests du JarvisClient via respx (mock HTTP).

Aucune dépendance Qt — testable en CI sans display.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from jarvis.gui.client import (
    ChatResult,
    JarvisClient,
    JarvisClientError,
)


@pytest.fixture
async def client() -> JarvisClient:
    c = JarvisClient(base_url="http://test.local")
    yield c
    await c.aclose()


# ---------------------------------------------------------------------------
# ChatResult
# ---------------------------------------------------------------------------


class TestChatResult:
    def test_from_completed(self) -> None:
        r = ChatResult.from_json(
            {
                "status": "completed",
                "session_id": "s1",
                "final_answer": "ok",
                "actions": [{"tool": "fake", "success": True}],
                "iterations": 1,
                "resume_token": None,
                "confirmation": None,
                "errors": [],
            }
        )
        assert r.status == "completed"
        assert r.is_done
        assert not r.needs_confirmation

    def test_from_confirmation(self) -> None:
        r = ChatResult.from_json(
            {
                "status": "confirmation_required",
                "session_id": "s1",
                "final_answer": None,
                "actions": [],
                "iterations": 0,
                "resume_token": "rt_abc",
                "confirmation": {"tool": "write", "reason": "danger"},
                "errors": [],
            }
        )
        assert r.needs_confirmation
        assert r.resume_token == "rt_abc"
        assert not r.is_done


# ---------------------------------------------------------------------------
# chat()
# ---------------------------------------------------------------------------


class TestChat:
    @respx.mock
    async def test_completed(self, client) -> None:
        respx.post("http://test.local/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "completed",
                    "session_id": "s1",
                    "final_answer": "Tâche OK",
                    "actions": [
                        {
                            "tool": "fake_list",
                            "success": True,
                            "summary": "ok",
                            "error": "",
                            "duration_s": 0.1,
                        }
                    ],
                    "iterations": 1,
                    "resume_token": None,
                    "confirmation": None,
                    "errors": [],
                },
            )
        )
        result = await client.chat("liste les fichiers")
        assert result.is_done
        assert result.final_answer == "Tâche OK"
        assert len(result.actions) == 1

    @respx.mock
    async def test_passes_session_id(self, client) -> None:
        route = respx.post("http://test.local/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "completed",
                    "session_id": "my-sess",
                    "final_answer": "ok",
                    "actions": [],
                    "iterations": 0,
                    "resume_token": None,
                    "confirmation": None,
                    "errors": [],
                },
            )
        )
        await client.chat("x", session_id="my-sess")
        body = route.calls[-1].request.content
        assert b"my-sess" in body

    @respx.mock
    async def test_confirmation_required(self, client) -> None:
        respx.post("http://test.local/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "confirmation_required",
                    "session_id": "s1",
                    "final_answer": None,
                    "actions": [],
                    "iterations": 0,
                    "resume_token": "rt_xyz",
                    "confirmation": {
                        "tool": "write_file",
                        "arguments": {"path": "x"},
                        "reason": "scope dangereux",
                        "required_scopes": ["fs.write"],
                    },
                    "errors": [],
                },
            )
        )
        result = await client.chat("écris x")
        assert result.needs_confirmation
        assert result.confirmation["tool"] == "write_file"

    @respx.mock
    async def test_http_error_raises(self, client) -> None:
        respx.post("http://test.local/chat").mock(
            return_value=httpx.Response(500, text="boom")
        )
        with pytest.raises(JarvisClientError, match="500"):
            await client.chat("x")

    @respx.mock
    async def test_network_error_raises(self, client) -> None:
        respx.post("http://test.local/chat").mock(
            side_effect=httpx.ConnectError("refused")
        )
        with pytest.raises(JarvisClientError, match="réseau"):
            await client.chat("x")


# ---------------------------------------------------------------------------
# confirm()
# ---------------------------------------------------------------------------


class TestConfirm:
    @respx.mock
    async def test_accepted(self, client) -> None:
        respx.post("http://test.local/chat/confirm").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "completed",
                    "session_id": "s1",
                    "final_answer": "fait",
                    "actions": [{"tool": "x", "success": True, "summary": "ok", "error": "", "duration_s": 0}],
                    "iterations": 1,
                    "resume_token": None,
                    "confirmation": None,
                    "errors": [],
                },
            )
        )
        result = await client.confirm("rt_abc", "accepted")
        assert result.is_done
        assert result.final_answer == "fait"

    @respx.mock
    async def test_expired_token(self, client) -> None:
        respx.post("http://test.local/chat/confirm").mock(
            return_value=httpx.Response(410, text="expired")
        )
        with pytest.raises(JarvisClientError, match="expiré"):
            await client.confirm("rt_old", "accepted")

    async def test_invalid_decision(self, client) -> None:
        with pytest.raises(ValueError):
            await client.confirm("rt", "maybe")


# ---------------------------------------------------------------------------
# Tools / memory / admin
# ---------------------------------------------------------------------------


class TestTools:
    @respx.mock
    async def test_list(self, client) -> None:
        respx.get("http://test.local/tools").mock(
            return_value=httpx.Response(
                200,
                json={
                    "tools": [
                        {
                            "name": "read_file",
                            "description": "lit",
                            "scopes": ["fs.read"],
                            "requires_confirmation": False,
                            "parameters_schema": {"type": "object"},
                        }
                    ],
                    "session_id": None,
                },
            )
        )
        tools = await client.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "read_file"


class TestMemory:
    @respx.mock
    async def test_search(self, client) -> None:
        respx.get("http://test.local/memory/search").mock(
            return_value=httpx.Response(
                200, json={"hits": [], "count": 0}
            )
        )
        hits = await client.search_memory("python")
        assert hits == []

    @respx.mock
    async def test_delete_success(self, client) -> None:
        respx.delete("http://test.local/memory/abc").mock(
            return_value=httpx.Response(200, json={"deleted": True})
        )
        assert await client.delete_memory("abc") is True

    @respx.mock
    async def test_delete_missing(self, client) -> None:
        respx.delete("http://test.local/memory/ghost").mock(
            return_value=httpx.Response(404, text="not found")
        )
        assert await client.delete_memory("ghost") is False


class TestAdmin:
    @respx.mock
    async def test_health(self, client) -> None:
        respx.get("http://test.local/health").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "ok",
                    "version": "0.1.0",
                    "llm_available": True,
                    "tools_count": 5,
                    "memory_count": 0,
                },
            )
        )
        h = await client.health()
        assert h["status"] == "ok"

    @respx.mock
    async def test_sessions(self, client) -> None:
        respx.get("http://test.local/sessions").mock(
            return_value=httpx.Response(
                200, json={"sessions": [{"session_id": "s1", "role": "default", "has_pending_resume": False, "active_scopes": []}]}
            )
        )
        s = await client.list_sessions()
        assert s[0]["session_id"] == "s1"


# ---------------------------------------------------------------------------
# Auth Bearer
# ---------------------------------------------------------------------------


class TestAuth:
    @respx.mock
    async def test_token_in_authorization_header(self) -> None:
        c = JarvisClient("http://test.local", token="secret-abc")
        try:
            route = respx.get("http://test.local/health").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "version": "0.1.0",
                        "llm_available": True,
                        "tools_count": 0,
                        "memory_count": 0,
                    },
                )
            )
            await c.health()
            sent_auth = route.calls[-1].request.headers.get("authorization")
            assert sent_auth == "Bearer secret-abc"
        finally:
            await c.aclose()

    async def test_no_token_no_header(self) -> None:
        c = JarvisClient("http://test.local")
        try:
            # On vérifie juste que le client ne pose pas de header auth
            assert "authorization" not in {
                k.lower() for k in c._client.headers.keys()
            }
        finally:
            await c.aclose()
