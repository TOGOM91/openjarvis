"""Tests des routes /memory."""

from __future__ import annotations

from jarvis.capabilities.memory.base import MemoryRecord


class TestMemorySearch:
    async def test_empty_memory(self, client) -> None:
        resp = await client.get("/memory/search")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 0
        assert data["hits"] == []

    async def test_search_finds_record(self, client, mock_app_state) -> None:
        await mock_app_state.memory.write(
            MemoryRecord(content="J'aime Python", tags=["pref"])
        )
        resp = await client.get("/memory/search?query=Python")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert "Python" in data["hits"][0]["content"]

    async def test_filter_by_tags(self, client, mock_app_state) -> None:
        await mock_app_state.memory.write(
            MemoryRecord(content="a", tags=["x"])
        )
        await mock_app_state.memory.write(
            MemoryRecord(content="b", tags=["y"])
        )
        resp = await client.get("/memory/search?tags=x")
        data = resp.json()
        assert data["count"] == 1
        assert data["hits"][0]["content"] == "a"

    async def test_limit_respected(self, client, mock_app_state) -> None:
        for i in range(10):
            await mock_app_state.memory.write(MemoryRecord(content=f"r{i}"))
        resp = await client.get("/memory/search?limit=3")
        data = resp.json()
        assert data["count"] == 3


class TestMemoryDelete:
    async def test_delete_existing(self, client, mock_app_state) -> None:
        rid = await mock_app_state.memory.write(MemoryRecord(content="x"))
        resp = await client.delete(f"/memory/{rid}")
        assert resp.status_code == 200
        assert resp.json()["deleted"] is True

    async def test_delete_missing_404(self, client) -> None:
        resp = await client.delete("/memory/ghost_id")
        assert resp.status_code == 404
