"""Tests de WorkingMemory."""

from __future__ import annotations

import asyncio
import time

import pytest

from jarvis.capabilities.memory.base import MemoryQuery, MemoryRecord
from jarvis.capabilities.memory.working import WorkingMemory


# ---------------------------------------------------------------------------
# Lecture / écriture basiques
# ---------------------------------------------------------------------------


class TestBasic:
    async def test_write_read_roundtrip(self) -> None:
        mem = WorkingMemory()
        r = MemoryRecord(content="hello", tags=["t1"])
        rid = await mem.write(r)
        assert rid == r.id
        got = await mem.read(rid)
        assert got is not None
        assert got.content == "hello"

    async def test_read_missing_returns_none(self) -> None:
        mem = WorkingMemory()
        assert await mem.read("nope") is None

    async def test_delete_removes(self) -> None:
        mem = WorkingMemory()
        rid = await mem.write(MemoryRecord(content="x"))
        assert await mem.delete(rid) is True
        assert await mem.read(rid) is None

    async def test_delete_missing_returns_false(self) -> None:
        mem = WorkingMemory()
        assert await mem.delete("ghost") is False

    async def test_count(self) -> None:
        mem = WorkingMemory()
        assert await mem.count() == 0
        for i in range(3):
            await mem.write(MemoryRecord(content=str(i)))
        assert await mem.count() == 3

    async def test_write_same_id_replaces(self) -> None:
        """Upsert : écrire avec un id existant met à jour."""
        mem = WorkingMemory()
        r = MemoryRecord(id="fixed", content="v1")
        await mem.write(r)
        r2 = MemoryRecord(id="fixed", content="v2")
        await mem.write(r2)
        got = await mem.read("fixed")
        assert got is not None
        assert got.content == "v2"
        assert await mem.count() == 1


# ---------------------------------------------------------------------------
# Recherche
# ---------------------------------------------------------------------------


class TestSearch:
    async def test_search_by_tag(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="a", tags=["x"]))
        await mem.write(MemoryRecord(content="b", tags=["y"]))
        hits = await mem.search(MemoryQuery(tags=["x"]))
        assert len(hits) == 1
        assert hits[0].record.content == "a"

    async def test_search_by_session(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="a", session_id="s1"))
        await mem.write(MemoryRecord(content="b", session_id="s2"))
        hits = await mem.search(MemoryQuery(session_id="s1"))
        assert len(hits) == 1
        assert hits[0].record.session_id == "s1"

    async def test_search_by_text_substring(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="J'aime le café au lait"))
        await mem.write(MemoryRecord(content="Le thé est sympa aussi"))
        hits = await mem.search(MemoryQuery(text="café"))
        assert len(hits) == 1

    async def test_search_min_importance(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="low", importance=0.1))
        await mem.write(MemoryRecord(content="high", importance=0.9))
        hits = await mem.search(MemoryQuery(min_importance=0.5))
        assert len(hits) == 1
        assert hits[0].record.content == "high"

    async def test_search_sorted_by_importance_desc(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="med", importance=0.5))
        await mem.write(MemoryRecord(content="hi", importance=0.9))
        await mem.write(MemoryRecord(content="lo", importance=0.1))
        hits = await mem.search(MemoryQuery())
        contents = [h.record.content for h in hits]
        assert contents == ["hi", "med", "lo"]

    async def test_search_limit(self) -> None:
        mem = WorkingMemory()
        for i in range(10):
            await mem.write(MemoryRecord(content=f"r{i}"))
        hits = await mem.search(MemoryQuery(limit=3))
        assert len(hits) == 3

    async def test_search_multiple_tags_must_all_match(self) -> None:
        mem = WorkingMemory()
        await mem.write(MemoryRecord(content="a", tags=["x", "y"]))
        await mem.write(MemoryRecord(content="b", tags=["x"]))
        hits = await mem.search(MemoryQuery(tags=["x", "y"]))
        assert len(hits) == 1
        assert hits[0].record.content == "a"


# ---------------------------------------------------------------------------
# Expiration (TTL)
# ---------------------------------------------------------------------------


class TestExpiration:
    async def test_expired_record_not_returned_by_read(self) -> None:
        mem = WorkingMemory()
        # TTL très court, on attend qu'il expire
        r = MemoryRecord(
            content="x",
            ttl_s=0.05,
            created_at=time.time() - 1.0,  # déjà expiré
        )
        rid = await mem.write(r)
        assert await mem.read(rid) is None

    async def test_expired_record_not_returned_by_search(self) -> None:
        mem = WorkingMemory()
        await mem.write(
            MemoryRecord(
                content="dead", ttl_s=0.05, created_at=time.time() - 1.0
            )
        )
        await mem.write(MemoryRecord(content="alive"))
        hits = await mem.search(MemoryQuery())
        contents = {h.record.content for h in hits}
        assert "dead" not in contents
        assert "alive" in contents

    async def test_cleanup_expired_removes(self) -> None:
        mem = WorkingMemory()
        await mem.write(
            MemoryRecord(content="a", ttl_s=0.05, created_at=time.time() - 1)
        )
        await mem.write(MemoryRecord(content="b"))  # permanent
        n = await mem.cleanup_expired()
        assert n == 1
        assert await mem.count() == 1

    async def test_no_ttl_means_permanent(self) -> None:
        mem = WorkingMemory()
        r = MemoryRecord(content="forever", created_at=time.time() - 1_000_000)
        rid = await mem.write(r)
        assert await mem.read(rid) is not None


# ---------------------------------------------------------------------------
# Eviction LRU
# ---------------------------------------------------------------------------


class TestLRUEviction:
    async def test_evicts_oldest_when_full(self) -> None:
        mem = WorkingMemory(max_size=3)
        ids = []
        for i in range(3):
            rid = await mem.write(MemoryRecord(content=f"r{i}"))
            ids.append(rid)
        # Le 4e doit évincer le plus ancien
        await mem.write(MemoryRecord(content="r3"))
        assert await mem.read(ids[0]) is None  # évincé
        assert await mem.count() == 3

    async def test_read_marks_as_recent(self) -> None:
        """Après read sur r0, r1 devrait être le LRU à évincer."""
        mem = WorkingMemory(max_size=3)
        r0 = await mem.write(MemoryRecord(content="r0"))
        r1 = await mem.write(MemoryRecord(content="r1"))
        r2 = await mem.write(MemoryRecord(content="r2"))
        # Touch r0 → r1 devient LRU
        await mem.read(r0)
        await mem.write(MemoryRecord(content="r3"))
        # r1 doit avoir été évincé
        assert await mem.read(r0) is not None
        assert await mem.read(r1) is None
        assert await mem.read(r2) is not None

    async def test_protected_importance_not_evicted(self) -> None:
        mem = WorkingMemory(max_size=2, protected_importance=0.9)
        protected = await mem.write(
            MemoryRecord(content="critical", importance=0.95)
        )
        for i in range(5):
            await mem.write(MemoryRecord(content=f"r{i}", importance=0.1))
        # Le record protégé doit toujours être là
        assert await mem.read(protected) is not None

    async def test_max_size_zero_invalid(self) -> None:
        with pytest.raises(ValueError):
            WorkingMemory(max_size=0)


# ---------------------------------------------------------------------------
# Concurrence
# ---------------------------------------------------------------------------


class TestConcurrency:
    async def test_concurrent_writes_safe(self) -> None:
        """100 coroutines × 10 writes : aucune ne doit corrompre l'état."""
        mem = WorkingMemory(max_size=10_000)

        async def worker(tid: int) -> None:
            for i in range(10):
                await mem.write(
                    MemoryRecord(content=f"t{tid}-i{i}", tags=[f"t{tid}"])
                )

        await asyncio.gather(*[worker(t) for t in range(100)])
        assert await mem.count() == 1000
