"""Tests d'EpisodicMemory (SQLite)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from jarvis.capabilities.memory.base import MemoryQuery, MemoryRecord
from jarvis.capabilities.memory.episodic import EpisodicMemory


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def mem(tmp_path: Path):
    m = EpisodicMemory(tmp_path / "episodic.db")
    yield m
    await m.aclose()


# ---------------------------------------------------------------------------
# Basique
# ---------------------------------------------------------------------------


class TestBasic:
    async def test_write_read_roundtrip(self, mem: EpisodicMemory) -> None:
        r = MemoryRecord(
            content="hello",
            data={"k": "v", "n": 3},
            tags=["t1", "t2"],
            session_id="s1",
            importance=0.7,
        )
        rid = await mem.write(r)
        got = await mem.read(rid)
        assert got is not None
        assert got.content == "hello"
        assert got.data == {"k": "v", "n": 3}
        assert set(got.tags) == {"t1", "t2"}
        assert got.session_id == "s1"
        assert got.importance == 0.7

    async def test_read_missing(self, mem: EpisodicMemory) -> None:
        assert await mem.read("ghost") is None

    async def test_delete(self, mem: EpisodicMemory) -> None:
        rid = await mem.write(MemoryRecord(content="x"))
        assert await mem.delete(rid) is True
        assert await mem.read(rid) is None

    async def test_count(self, mem: EpisodicMemory) -> None:
        assert await mem.count() == 0
        for i in range(5):
            await mem.write(MemoryRecord(content=f"r{i}"))
        assert await mem.count() == 5

    async def test_upsert(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(id="fixed", content="v1"))
        await mem.write(MemoryRecord(id="fixed", content="v2"))
        got = await mem.read("fixed")
        assert got is not None
        assert got.content == "v2"
        assert await mem.count() == 1


# ---------------------------------------------------------------------------
# Persistance disque
# ---------------------------------------------------------------------------


class TestPersistence:
    async def test_persists_across_reopens(self, tmp_path: Path) -> None:
        path = tmp_path / "persist.db"
        m1 = EpisodicMemory(path)
        rid = await m1.write(MemoryRecord(content="persisted"))
        await m1.aclose()

        m2 = EpisodicMemory(path)
        got = await m2.read(rid)
        assert got is not None
        assert got.content == "persisted"
        await m2.aclose()

    async def test_creates_parent_directory(self, tmp_path: Path) -> None:
        deep = tmp_path / "a" / "b" / "c" / "ep.db"
        m = EpisodicMemory(deep)
        assert deep.parent.is_dir()
        await m.aclose()


# ---------------------------------------------------------------------------
# Recherche
# ---------------------------------------------------------------------------


class TestSearch:
    async def test_by_session(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(content="a", session_id="s1"))
        await mem.write(MemoryRecord(content="b", session_id="s2"))
        hits = await mem.search(MemoryQuery(session_id="s1"))
        assert len(hits) == 1
        assert hits[0].record.content == "a"

    async def test_by_tags_all_required(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(content="a", tags=["x", "y"]))
        await mem.write(MemoryRecord(content="b", tags=["x"]))
        await mem.write(MemoryRecord(content="c", tags=["y", "z"]))
        hits = await mem.search(MemoryQuery(tags=["x", "y"]))
        assert len(hits) == 1
        assert hits[0].record.content == "a"

    async def test_by_text(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(content="J'aime le café"))
        await mem.write(MemoryRecord(content="Le thé est bien"))
        hits = await mem.search(MemoryQuery(text="café"))
        assert len(hits) == 1

    async def test_by_min_importance(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(content="lo", importance=0.1))
        await mem.write(MemoryRecord(content="hi", importance=0.9))
        hits = await mem.search(MemoryQuery(min_importance=0.5))
        assert {h.record.content for h in hits} == {"hi"}

    async def test_sorted_by_importance_desc(self, mem: EpisodicMemory) -> None:
        await mem.write(MemoryRecord(content="med", importance=0.5))
        await mem.write(MemoryRecord(content="hi", importance=0.9))
        await mem.write(MemoryRecord(content="lo", importance=0.1))
        hits = await mem.search(MemoryQuery())
        assert [h.record.content for h in hits] == ["hi", "med", "lo"]

    async def test_limit(self, mem: EpisodicMemory) -> None:
        for i in range(10):
            await mem.write(MemoryRecord(content=f"r{i}"))
        hits = await mem.search(MemoryQuery(limit=3))
        assert len(hits) == 3


# ---------------------------------------------------------------------------
# Expiration
# ---------------------------------------------------------------------------


class TestExpiration:
    async def test_expired_read_returns_none_and_deletes(
        self, mem: EpisodicMemory
    ) -> None:
        r = MemoryRecord(
            content="dead", ttl_s=0.05, created_at=time.time() - 1.0
        )
        rid = await mem.write(r)
        assert await mem.read(rid) is None
        # Vérifie suppression effective
        assert await mem.count() == 0

    async def test_expired_search_filtered(self, mem: EpisodicMemory) -> None:
        await mem.write(
            MemoryRecord(content="dead", ttl_s=0.05, created_at=time.time() - 1)
        )
        await mem.write(MemoryRecord(content="alive"))
        hits = await mem.search(MemoryQuery())
        assert {h.record.content for h in hits} == {"alive"}

    async def test_cleanup_expired_count(self, mem: EpisodicMemory) -> None:
        for i in range(5):
            await mem.write(
                MemoryRecord(
                    content=f"dead{i}",
                    ttl_s=0.05,
                    created_at=time.time() - 1.0,
                )
            )
        await mem.write(MemoryRecord(content="alive"))
        n = await mem.cleanup_expired()
        assert n == 5
        assert await mem.count() == 1

    async def test_count_excludes_expired(self, mem: EpisodicMemory) -> None:
        await mem.write(
            MemoryRecord(content="dead", ttl_s=0.05, created_at=time.time() - 1)
        )
        await mem.write(MemoryRecord(content="alive"))
        assert await mem.count() == 1


# ---------------------------------------------------------------------------
# Concurrence
# ---------------------------------------------------------------------------


class TestConcurrency:
    async def test_concurrent_writes_no_corruption(
        self, mem: EpisodicMemory
    ) -> None:
        async def worker(tid: int) -> None:
            for i in range(20):
                await mem.write(
                    MemoryRecord(content=f"t{tid}-i{i}", session_id=f"s{tid}")
                )

        await asyncio.gather(*[worker(t) for t in range(20)])
        assert await mem.count() == 400


# ---------------------------------------------------------------------------
# Sérialisation des données
# ---------------------------------------------------------------------------


class TestSerialization:
    async def test_complex_data_roundtrip(self, mem: EpisodicMemory) -> None:
        complex_data = {
            "list": [1, 2, 3],
            "nested": {"k": ["a", "b"]},
            "unicode": "café — éàü",
        }
        rid = await mem.write(MemoryRecord(content="x", data=complex_data))
        got = await mem.read(rid)
        assert got is not None
        assert got.data == complex_data
