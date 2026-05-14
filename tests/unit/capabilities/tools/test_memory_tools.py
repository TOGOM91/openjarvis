"""Tests des tools mémoire."""

from __future__ import annotations

import pytest

from jarvis.capabilities.memory.working import WorkingMemory
from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.capabilities.tools.memory import (
    all_memory_tools,
    forget,
    recall,
    remember,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _FakeSession:
    def __init__(self, sid: str) -> None:
        self.session_id = sid


@pytest.fixture
def ctx() -> ToolContext:
    store = WorkingMemory()
    return ToolContext(
        session=_FakeSession("s1"),
        extras={"memory_store": store},
    )


# ---------------------------------------------------------------------------
# remember
# ---------------------------------------------------------------------------


class TestRemember:
    async def test_writes_record(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            remember,
            {"content": "L'utilisateur préfère Python.", "tags": ["preference"], "importance": 0.8},
            ctx=ctx,
        )
        assert r.success
        rid = r.data
        assert rid.startswith("mem_")
        # On vérifie dans le store
        got = await ctx.extras["memory_store"].read(rid)
        assert got is not None
        assert got.content == "L'utilisateur préfère Python."
        assert "preference" in got.tags
        assert got.importance == 0.8
        assert got.session_id == "s1"

    async def test_no_session(self) -> None:
        """Si pas de session dans ctx, session_id du record reste None."""
        store = WorkingMemory()
        ctx = ToolContext(extras={"memory_store": store})
        r = await execute_tool_func(
            remember, {"content": "x"}, ctx=ctx
        )
        assert r.success
        got = await store.read(r.data)
        assert got is not None
        assert got.session_id is None

    async def test_missing_store_fails(self) -> None:
        r = await execute_tool_func(remember, {"content": "x"}, ctx=ToolContext())
        assert not r.success
        assert "memory_store" in r.error


# ---------------------------------------------------------------------------
# recall
# ---------------------------------------------------------------------------


class TestRecall:
    async def test_finds_by_substring(self, ctx: ToolContext) -> None:
        await execute_tool_func(
            remember, {"content": "J'aime Python"}, ctx=ctx
        )
        await execute_tool_func(
            remember, {"content": "Le café est important"}, ctx=ctx
        )
        r = await execute_tool_func(recall, {"query": "Python"}, ctx=ctx)
        assert r.success
        assert len(r.data) == 1
        assert "Python" in r.data[0]["content"]

    async def test_returns_serializable_dicts(self, ctx: ToolContext) -> None:
        await execute_tool_func(
            remember,
            {"content": "fact", "tags": ["t1"], "importance": 0.7},
            ctx=ctx,
        )
        r = await execute_tool_func(recall, {"query": "fact"}, ctx=ctx)
        assert r.success
        hit = r.data[0]
        assert "id" in hit
        assert "content" in hit
        assert "score" in hit
        assert "tags" in hit
        assert "importance" in hit

    async def test_filters_by_tags(self, ctx: ToolContext) -> None:
        await execute_tool_func(
            remember, {"content": "a", "tags": ["x"]}, ctx=ctx
        )
        await execute_tool_func(
            remember, {"content": "b", "tags": ["y"]}, ctx=ctx
        )
        r = await execute_tool_func(
            recall, {"query": "", "tags": ["x"]}, ctx=ctx
        )
        assert r.success
        contents = {h["content"] for h in r.data}
        assert contents == {"a"}

    async def test_session_scope_filters(self, ctx: ToolContext) -> None:
        # Record session s1 (via ctx) puis on cherche dans s1 uniquement
        await execute_tool_func(
            remember, {"content": "s1-fact"}, ctx=ctx
        )
        # Record dans une autre session (manuel, en bypassant le tool)
        from jarvis.capabilities.memory.base import MemoryRecord

        await ctx.extras["memory_store"].write(
            MemoryRecord(content="s2-fact", session_id="s2")
        )
        r = await execute_tool_func(
            recall,
            {"query": "fact", "session_scope": True},
            ctx=ctx,
        )
        assert r.success
        assert {h["content"] for h in r.data} == {"s1-fact"}

    async def test_limit(self, ctx: ToolContext) -> None:
        for i in range(10):
            await execute_tool_func(
                remember, {"content": f"fact-{i}"}, ctx=ctx
            )
        r = await execute_tool_func(
            recall, {"query": "fact", "limit": 3}, ctx=ctx
        )
        assert r.success
        assert len(r.data) == 3


# ---------------------------------------------------------------------------
# forget
# ---------------------------------------------------------------------------


class TestForget:
    async def test_deletes_existing(self, ctx: ToolContext) -> None:
        r1 = await execute_tool_func(
            remember, {"content": "to forget"}, ctx=ctx
        )
        rid = r1.data
        r2 = await execute_tool_func(
            forget, {"record_id": rid}, ctx=ctx
        )
        assert r2.success
        # Vérifie qu'il est bien parti
        got = await ctx.extras["memory_store"].read(rid)
        assert got is None

    async def test_missing_returns_failure(self, ctx: ToolContext) -> None:
        r = await execute_tool_func(
            forget, {"record_id": "ghost_id"}, ctx=ctx
        )
        assert not r.success
        assert r.error_type == "NotFound"


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


class TestBundle:
    def test_all_memory_tools(self) -> None:
        names = {t.name for t in all_memory_tools()}
        assert names == {"remember", "recall", "forget"}
