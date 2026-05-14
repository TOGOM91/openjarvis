"""Tests de SemanticMemory.

On teste ``InMemorySemanticMemory`` avec un fake embedder déterministe — ça
valide la logique du RAG sans dépendre de ChromaDB ou Ollama.

Les tests ``ChromaSemanticMemory`` sont skip par défaut sauf si chromadb
est installé.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import pytest

from jarvis.capabilities.memory.base import MemoryQuery, MemoryRecord
from jarvis.capabilities.memory.semantic import (
    InMemorySemanticMemory,
    _cosine,
)


# ---------------------------------------------------------------------------
# Fake embedder
# ---------------------------------------------------------------------------


async def fake_embed(text: str) -> list[float]:
    """Embedder déterministe basé sur du hashing + dims mot-clés.

    Le même texte → même vecteur. La présence des mêmes mots-clés dans
    deux textes augmente significativement leur cosine similarity, ce qui
    permet de tester la logique du RAG.

    Conception : 8 dims "mots-clés" (poids fort) + 8 dims hash (poids faible)
    pour départager les textes sans aucun mot-clé commun.
    """
    vocab = ["café", "thé", "python", "code", "fichier", "dossier", "réseau", "ia"]
    text_lower = text.lower()
    word_dims = [3.0 if w in text_lower else 0.0 for w in vocab]
    # Hash atténué — ne sert qu'à départager les textes sans mots-clés
    h = hashlib.sha256(text.encode("utf-8")).digest()
    hash_dims = [(b - 128) / 1280.0 for b in h[:8]]
    return word_dims + hash_dims


# ---------------------------------------------------------------------------
# Cosine
# ---------------------------------------------------------------------------


class TestCosine:
    def test_identical_is_max(self) -> None:
        v = [1.0, 2.0, 3.0]
        assert _cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_is_half(self) -> None:
        # cos(90°) = 0 → normalisé = 0.5
        assert _cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.5)

    def test_opposite_is_zero(self) -> None:
        # cos(180°) = -1 → normalisé = 0
        assert _cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(0.0)

    def test_empty_returns_zero(self) -> None:
        assert _cosine([], []) == 0.0

    def test_mismatched_returns_zero(self) -> None:
        assert _cosine([1.0], [1.0, 2.0]) == 0.0

    def test_zero_vector_returns_zero(self) -> None:
        assert _cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


# ---------------------------------------------------------------------------
# Basique
# ---------------------------------------------------------------------------


class TestBasic:
    async def test_write_and_read(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        r = MemoryRecord(content="J'aime le café")
        rid = await mem.write(r)
        got = await mem.read(rid)
        assert got is not None
        assert got.content == "J'aime le café"

    async def test_read_missing(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        assert await mem.read("ghost") is None

    async def test_delete(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        rid = await mem.write(MemoryRecord(content="x"))
        assert await mem.delete(rid) is True
        assert await mem.read(rid) is None

    async def test_count(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        for i in range(5):
            await mem.write(MemoryRecord(content=f"r{i}"))
        assert await mem.count() == 5


# ---------------------------------------------------------------------------
# Recherche sémantique
# ---------------------------------------------------------------------------


class TestSemanticSearch:
    async def test_text_query_finds_closest(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(MemoryRecord(content="J'adore le café noir le matin"))
        await mem.write(MemoryRecord(content="Le thé vert est apaisant"))
        await mem.write(MemoryRecord(content="Python est un langage de code"))

        # Query qui partage "café" avec le premier record
        hits = await mem.search(MemoryQuery(text="café préféré"))
        assert len(hits) >= 1
        # Le record sur le café doit être le plus haut
        assert "café" in hits[0].record.content
        # Score décroissant
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    async def test_search_without_text_returns_by_importance(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(MemoryRecord(content="med", importance=0.5))
        await mem.write(MemoryRecord(content="hi", importance=0.9))
        await mem.write(MemoryRecord(content="lo", importance=0.1))
        hits = await mem.search(MemoryQuery())
        assert [h.record.content for h in hits] == ["hi", "med", "lo"]

    async def test_filter_by_tags(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(MemoryRecord(content="a", tags=["x"]))
        await mem.write(MemoryRecord(content="b", tags=["y"]))
        hits = await mem.search(MemoryQuery(tags=["x"]))
        assert {h.record.content for h in hits} == {"a"}

    async def test_filter_by_session(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(MemoryRecord(content="a", session_id="s1"))
        await mem.write(MemoryRecord(content="b", session_id="s2"))
        hits = await mem.search(MemoryQuery(session_id="s1"))
        assert {h.record.content for h in hits} == {"a"}

    async def test_filter_by_min_importance(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(MemoryRecord(content="lo", importance=0.1))
        await mem.write(MemoryRecord(content="hi", importance=0.9))
        hits = await mem.search(
            MemoryQuery(text="anything", min_importance=0.5)
        )
        assert {h.record.content for h in hits} == {"hi"}

    async def test_limit(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        for i in range(10):
            await mem.write(MemoryRecord(content=f"r{i}"))
        hits = await mem.search(MemoryQuery(text="r", limit=3))
        assert len(hits) == 3


# ---------------------------------------------------------------------------
# Expiration
# ---------------------------------------------------------------------------


class TestExpiration:
    async def test_expired_read_returns_none(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        rid = await mem.write(
            MemoryRecord(
                content="dead",
                ttl_s=0.05,
                created_at=time.time() - 1.0,
            )
        )
        assert await mem.read(rid) is None

    async def test_expired_search_filtered(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        await mem.write(
            MemoryRecord(content="dead", ttl_s=0.05, created_at=time.time() - 1)
        )
        await mem.write(MemoryRecord(content="alive"))
        hits = await mem.search(MemoryQuery())
        assert {h.record.content for h in hits} == {"alive"}

    async def test_cleanup_expired(self) -> None:
        mem = InMemorySemanticMemory(embedder=fake_embed)
        for i in range(3):
            await mem.write(
                MemoryRecord(
                    content=f"dead{i}", ttl_s=0.05, created_at=time.time() - 1
                )
            )
        await mem.write(MemoryRecord(content="alive"))
        n = await mem.cleanup_expired()
        assert n == 3
        assert await mem.count() == 1


# ---------------------------------------------------------------------------
# ChromaDB (skip si non installé)
# ---------------------------------------------------------------------------


try:
    import chromadb  # noqa: F401

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


@pytest.mark.skipif(not CHROMADB_AVAILABLE, reason="chromadb non installé")
class TestChromaSemanticMemory:
    async def test_write_read_roundtrip(self, tmp_path: Path) -> None:
        from jarvis.capabilities.memory.semantic import ChromaSemanticMemory

        mem = ChromaSemanticMemory(
            path=tmp_path / "chroma",
            embedder=fake_embed,
            collection_name="test",
        )
        r = MemoryRecord(content="hello world", tags=["test"], importance=0.7)
        rid = await mem.write(r)
        got = await mem.read(rid)
        assert got is not None
        assert got.content == "hello world"
        assert "test" in got.tags
        assert got.importance == 0.7

    async def test_search_returns_closest(self, tmp_path: Path) -> None:
        from jarvis.capabilities.memory.semantic import ChromaSemanticMemory

        mem = ChromaSemanticMemory(
            path=tmp_path / "chroma2",
            embedder=fake_embed,
            collection_name="test2",
        )
        await mem.write(MemoryRecord(content="J'aime le café"))
        await mem.write(MemoryRecord(content="Python est génial"))
        hits = await mem.search(MemoryQuery(text="café"))
        assert len(hits) >= 1
        # Le premier hit doit être le record sur le café
        assert "café" in hits[0].record.content
