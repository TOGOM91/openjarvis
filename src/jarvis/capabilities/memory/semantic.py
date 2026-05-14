"""Semantic memory — RAG vectoriel via ChromaDB.

Usage : faits, préférences, documents indexés pour rappel par similarité
sémantique. C'est ce qu'on consulte pour des questions comme :
- "Qu'est-ce que l'utilisateur préfère comme style de code ?"
- "Quelles infos sur le projet X ai-je déjà extraites ?"

Deux implémentations :

1. ``ChromaSemanticMemory`` : ChromaDB persistant local. Lazy-imported pour
   ne pas crasher si chromadb n'est pas installé (extra ``[memory]``).

2. ``InMemorySemanticMemory`` : version pure-Python pour les tests et les
   environnements minimaux. Stocke les vecteurs dans un dict, calcule la
   cosine similarité à la main. Pas pour la prod, mais idéale pour tester
   la logique du RAG sans monter ChromaDB.

Les deux respectent l'interface ``SemanticStore`` (sous-classe de MemoryStore
avec écriture qui appelle ``embedder``).
"""

from __future__ import annotations

import math
import time
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path

from jarvis.capabilities.memory.base import (
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)

# Type d'un embedder : async function text → list[float]
Embedder = Callable[[str], Awaitable[list[float]]]


# ---------------------------------------------------------------------------
# Base commune
# ---------------------------------------------------------------------------


class SemanticStore(MemoryStore):
    """Sous-interface : un store sémantique a besoin d'un embedder.

    Les implémentations concrètes (ChromaDB, in-memory) héritent d'ici.
    """

    @abstractmethod
    async def write(self, record: MemoryRecord) -> str:
        """Persiste avec calcul d'embedding."""


# ---------------------------------------------------------------------------
# Implémentation in-memory (pour tests, sans dépendances)
# ---------------------------------------------------------------------------


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity entre deux vecteurs. Retourne 0..1
    (clampé : on ignore les similarités négatives qui n'ont pas de sens
    pour le ranking)."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    sim = dot / (norm_a * norm_b)
    # Cosine est dans [-1, 1] ; on normalise vers [0, 1] et on clampe
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))


class InMemorySemanticMemory(SemanticStore):
    """Implémentation pure-Python du store sémantique.

    Args:
        embedder: async function text → vector.

    Utile pour les tests et les environnements minimaux. Stockage en RAM,
    perdu à la fermeture du process.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        # rid → (record, vector)
        self._items: dict[str, tuple[MemoryRecord, list[float]]] = {}

    async def write(self, record: MemoryRecord) -> str:
        vec = await self._embedder(record.content)
        self._items[record.id] = (record, vec)
        return record.id

    async def read(self, record_id: str) -> MemoryRecord | None:
        item = self._items.get(record_id)
        if item is None:
            return None
        record, _ = item
        if record.is_expired():
            self._items.pop(record_id, None)
            return None
        return record

    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        # Filtrage préliminaire : session, tags, importance, expiration
        now = time.time()
        candidates: list[tuple[MemoryRecord, list[float]]] = []
        for record, vec in self._items.values():
            if record.is_expired(now):
                continue
            if query.session_id and record.session_id != query.session_id:
                continue
            if query.tags and not set(query.tags).issubset(set(record.tags)):
                continue
            if record.importance < query.min_importance:
                continue
            candidates.append((record, vec))

        # Recherche vectorielle si query.text fourni
        if query.text:
            q_vec = await self._embedder(query.text)
            scored = [
                MemoryHit(record=rec, score=_cosine(q_vec, vec))
                for rec, vec in candidates
            ]
            scored.sort(key=lambda h: -h.score)
        else:
            # Pas de query texte : tri par importance + récence
            scored = [
                MemoryHit(record=rec, score=1.0) for rec, _ in candidates
            ]
            scored.sort(
                key=lambda h: (-h.record.importance, -h.record.created_at)
            )

        return scored[: query.limit]

    async def delete(self, record_id: str) -> bool:
        return self._items.pop(record_id, None) is not None

    async def count(self) -> int:
        now = time.time()
        return sum(
            1 for rec, _ in self._items.values() if not rec.is_expired(now)
        )

    async def cleanup_expired(self) -> int:
        now = time.time()
        expired = [
            rid
            for rid, (rec, _) in self._items.items()
            if rec.is_expired(now)
        ]
        for rid in expired:
            self._items.pop(rid, None)
        return len(expired)


# ---------------------------------------------------------------------------
# Implémentation ChromaDB
# ---------------------------------------------------------------------------


class ChromaSemanticMemory(SemanticStore):
    """Implémentation ChromaDB persistante.

    Args:
        path: répertoire de persistance ChromaDB.
        embedder: async function text → vector.
        collection_name: nom de la collection ChromaDB. Permet de cloisonner
            plusieurs usages (preferences, task_outcomes, documents…) dans
            la même base.

    Raises:
        ImportError: si chromadb n'est pas installé. Installer via
            ``pip install jarvis[memory]``.
    """

    def __init__(
        self,
        path: str | Path,
        embedder: Embedder,
        collection_name: str = "jarvis_default",
    ) -> None:
        try:
            import chromadb
        except ImportError as e:  # pragma: no cover - dépend de l'install
            raise ImportError(
                "chromadb non installé. Faire `pip install jarvis[memory]`."
            ) from e
        self._chromadb = chromadb
        self._embedder = embedder
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.path))
        # embedding_function=None : on fournit nos propres embeddings
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,  # type: ignore[arg-type]
        )

    async def write(self, record: MemoryRecord) -> str:
        vec = await self._embedder(record.content)
        # ChromaDB stocke metadata en dict[str, str|int|float|bool], on
        # sérialise data et tags en strings.
        import json

        metadata = {
            "session_id": record.session_id or "",
            "created_at": record.created_at,
            "ttl_s": record.ttl_s if record.ttl_s is not None else -1.0,
            "importance": record.importance,
            "tags": json.dumps(record.tags),
            "data": json.dumps(record.data),
        }
        self._collection.upsert(
            ids=[record.id],
            embeddings=[vec],
            documents=[record.content],
            metadatas=[metadata],  # type: ignore[arg-type]
        )
        return record.id

    async def read(self, record_id: str) -> MemoryRecord | None:
        got = self._collection.get(ids=[record_id])
        if not got["ids"]:
            return None
        record = self._chroma_to_record(
            got["ids"][0],
            got["documents"][0] if got["documents"] else "",
            got["metadatas"][0] if got["metadatas"] else {},
        )
        if record.is_expired():
            await self.delete(record_id)
            return None
        return record

    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        # Préfiltrage en metadata où c'est possible
        where: dict | None = None
        conditions: list[dict] = []
        if query.session_id:
            conditions.append({"session_id": query.session_id})
        if query.min_importance > 0:
            conditions.append({"importance": {"$gte": query.min_importance}})
        if conditions:
            where = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        # Si pas de query texte, on fait un get filtré (pas de search vectorielle)
        if not query.text:
            got = self._collection.get(
                where=where,
                limit=query.limit * 4,  # buffer pour filtrage tags Python
            )
            records = [
                self._chroma_to_record(rid, doc, meta)
                for rid, doc, meta in zip(
                    got["ids"], got["documents"], got["metadatas"]
                )
            ]
            hits = [MemoryHit(record=r, score=1.0) for r in records]
        else:
            q_vec = await self._embedder(query.text)
            res = self._collection.query(
                query_embeddings=[q_vec],
                n_results=max(query.limit * 4, 20),
                where=where,
            )
            hits = []
            ids = res["ids"][0] if res["ids"] else []
            docs = res["documents"][0] if res["documents"] else []
            metas = res["metadatas"][0] if res["metadatas"] else []
            distances = res["distances"][0] if res["distances"] else []
            for rid, doc, meta, dist in zip(ids, docs, metas, distances):
                record = self._chroma_to_record(rid, doc, meta)
                # ChromaDB renvoie une distance L2 ou cosine selon config.
                # On normalise grossièrement en score [0,1] où 1 = très proche.
                score = max(0.0, min(1.0, 1.0 - dist / 2.0))
                hits.append(MemoryHit(record=record, score=score))

        # Filtrage expiration et tags en Python
        now = time.time()
        out: list[MemoryHit] = []
        required_tags = set(query.tags)
        for h in hits:
            if h.record.is_expired(now):
                continue
            if required_tags and not required_tags.issubset(set(h.record.tags)):
                continue
            out.append(h)
        return out[: query.limit]

    async def delete(self, record_id: str) -> bool:
        # ChromaDB ne renvoie pas le rowcount — on check l'existence d'abord
        existed = bool(self._collection.get(ids=[record_id])["ids"])
        if existed:
            self._collection.delete(ids=[record_id])
        return existed

    async def count(self) -> int:
        # ChromaDB compte tous, on n'a pas de filtre direct expiration → approximation
        return self._collection.count()

    async def cleanup_expired(self) -> int:
        # Approche : on récupère tous les ids avec ttl, on filtre en Python.
        # Pour de gros volumes, on partitionnerait en pages.
        all_records = self._collection.get()
        now = time.time()
        expired_ids = []
        for rid, meta in zip(all_records["ids"], all_records["metadatas"]):
            ttl = meta.get("ttl_s", -1.0)
            created = meta.get("created_at", 0.0)
            if ttl is not None and ttl > 0 and (created + ttl) <= now:
                expired_ids.append(rid)
        if expired_ids:
            self._collection.delete(ids=expired_ids)
        return len(expired_ids)

    # ---------------------- Helpers de conversion ------------------------
    @staticmethod
    def _chroma_to_record(rid: str, doc: str, meta: dict) -> MemoryRecord:
        import json

        ttl = meta.get("ttl_s")
        if ttl is not None and ttl < 0:
            ttl = None
        return MemoryRecord(
            id=rid,
            content=doc or "",
            data=json.loads(meta.get("data", "{}")),
            tags=json.loads(meta.get("tags", "[]")),
            session_id=meta.get("session_id") or None,
            created_at=meta.get("created_at", time.time()),
            ttl_s=ttl,
            importance=meta.get("importance", 0.5),
        )
