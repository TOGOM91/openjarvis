"""Episodic memory — SQLite persistant, requêtable.

Usage : historique structuré et requêtable des actions, conversations, et
faits importants. C'est ce qu'on consulte pour des questions comme :
- "Quelle commande j'ai exécutée hier sur le projet X ?"
- "Quels résultats ont produit mes 3 dernières tentatives de Y ?"

Schéma minimal (table unique ``records`` au MVP) :

    CREATE TABLE records (
        id              TEXT PRIMARY KEY,
        content         TEXT NOT NULL,
        data_json       TEXT,
        tags_json       TEXT,
        session_id      TEXT,
        created_at      REAL NOT NULL,
        ttl_s           REAL,
        importance      REAL NOT NULL DEFAULT 0.5
    );
    CREATE INDEX idx_session ON records(session_id);
    CREATE INDEX idx_created ON records(created_at DESC);

Pourquoi pas plusieurs tables (conversations, actions, facts) ?
Au MVP, simplicité > optimisation. Une table avec ``tags`` couvre tous les
usages. Si la table grossit (>1M rows) et que les queries deviennent lentes,
on partitionnera. C'est très facile : il suffira d'ajouter un champ ``type``
et un index dessus.

Async : sqlite3 est sync, mais on fait tourner les opérations dans un
``asyncio.to_thread`` pour ne pas bloquer l'event loop. À l'échelle visée
(quelques ops/sec), c'est plus que suffisant et ça évite une dépendance
``aiosqlite``.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

from jarvis.capabilities.memory.base import (
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)


# ---------------------------------------------------------------------------
# Schéma
# ---------------------------------------------------------------------------


_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id              TEXT PRIMARY KEY,
    content         TEXT NOT NULL,
    data_json       TEXT,
    tags_json       TEXT,
    session_id      TEXT,
    created_at      REAL NOT NULL,
    ttl_s           REAL,
    importance      REAL NOT NULL DEFAULT 0.5
);
CREATE INDEX IF NOT EXISTS idx_session ON records(session_id);
CREATE INDEX IF NOT EXISTS idx_created ON records(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_importance ON records(importance DESC);
"""


# ---------------------------------------------------------------------------
# Implémentation
# ---------------------------------------------------------------------------


class EpisodicMemory(MemoryStore):
    """Mémoire SQLite persistante.

    Args:
        path: chemin du fichier SQLite. Le répertoire parent est créé si
            absent.
        check_same_thread: pour sqlite3, désactivé car on appelle depuis
            plusieurs threads via asyncio.to_thread.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False : on utilisera un lock pour la sécurité
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None
        )
        # WAL : meilleures perfs en lecture concurrente
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        # Lock pour sérialiser les écritures (sqlite3 n'aime pas les threads simultanés)
        self._lock = asyncio.Lock()

    # ---------------------- Helpers de sérialisation ----------------------
    @staticmethod
    def _to_row(record: MemoryRecord) -> tuple:
        return (
            record.id,
            record.content,
            json.dumps(record.data, ensure_ascii=False),
            json.dumps(record.tags, ensure_ascii=False),
            record.session_id,
            record.created_at,
            record.ttl_s,
            record.importance,
        )

    @staticmethod
    def _from_row(row: tuple) -> MemoryRecord:
        return MemoryRecord(
            id=row[0],
            content=row[1],
            data=json.loads(row[2]) if row[2] else {},
            tags=json.loads(row[3]) if row[3] else [],
            session_id=row[4],
            created_at=row[5],
            ttl_s=row[6],
            importance=row[7],
        )

    # ---------------------- API publique ----------------------------------
    async def write(self, record: MemoryRecord) -> str:
        async with self._lock:
            await asyncio.to_thread(self._write_sync, record)
        return record.id

    def _write_sync(self, record: MemoryRecord) -> None:
        row = self._to_row(record)
        self._conn.execute(
            "INSERT OR REPLACE INTO records "
            "(id, content, data_json, tags_json, session_id, created_at, ttl_s, importance) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            row,
        )

    async def read(self, record_id: str) -> MemoryRecord | None:
        async with self._lock:
            row = await asyncio.to_thread(self._read_sync, record_id)
        if row is None:
            return None
        record = self._from_row(row)
        if record.is_expired():
            # On supprime à la volée (lazy cleanup)
            await self.delete(record_id)
            return None
        return record

    def _read_sync(self, record_id: str) -> tuple | None:
        cur = self._conn.execute(
            "SELECT id, content, data_json, tags_json, session_id, "
            "created_at, ttl_s, importance FROM records WHERE id = ?",
            (record_id,),
        )
        return cur.fetchone()

    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        async with self._lock:
            rows = await asyncio.to_thread(self._search_sync, query)
        # Filtrage expirés en Python (plus simple que SQL)
        now = time.time()
        records = [self._from_row(r) for r in rows]
        records = [r for r in records if not r.is_expired(now)]
        # Filtrage tags : SQL ne peut pas faire un "tous tags présents" facilement,
        # donc on filtre en Python.
        if query.tags:
            required = set(query.tags)
            records = [r for r in records if required.issubset(set(r.tags))]
        # Filtrage texte (substring case-insensitive) — primitif mais utile
        if query.text:
            needle = query.text.lower()
            records = [r for r in records if needle in r.content.lower()]
        return [MemoryHit(record=r, score=1.0) for r in records[: query.limit]]

    def _search_sync(self, query: MemoryQuery) -> list[tuple]:
        # On construit la query : critères qu'on peut faire en SQL
        # (session_id, min_importance), tri par importance/created_at desc.
        # Tags et text sont filtrés en Python (cf. search).
        where: list[str] = []
        params: list = []
        if query.session_id:
            where.append("session_id = ?")
            params.append(query.session_id)
        if query.min_importance > 0:
            where.append("importance >= ?")
            params.append(query.min_importance)
        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        # On prend un peu plus que limit pour absorber les filtres Python
        sql = (
            "SELECT id, content, data_json, tags_json, session_id, "
            "created_at, ttl_s, importance FROM records"
            + where_sql
            + " ORDER BY importance DESC, created_at DESC LIMIT ?"
        )
        params.append(max(query.limit * 4, 50))  # buffer pour filtrage Python
        cur = self._conn.execute(sql, params)
        return cur.fetchall()

    async def delete(self, record_id: str) -> bool:
        async with self._lock:
            return await asyncio.to_thread(self._delete_sync, record_id)

    def _delete_sync(self, record_id: str) -> bool:
        cur = self._conn.execute(
            "DELETE FROM records WHERE id = ?", (record_id,)
        )
        return cur.rowcount > 0

    async def count(self) -> int:
        async with self._lock:
            return await asyncio.to_thread(self._count_sync)

    def _count_sync(self) -> int:
        # On compte les non-expirés
        now = time.time()
        cur = self._conn.execute(
            "SELECT COUNT(*) FROM records WHERE ttl_s IS NULL OR (created_at + ttl_s) > ?",
            (now,),
        )
        return cur.fetchone()[0]

    async def cleanup_expired(self) -> int:
        """Suppression atomique des expirés."""
        async with self._lock:
            return await asyncio.to_thread(self._cleanup_expired_sync)

    def _cleanup_expired_sync(self) -> int:
        now = time.time()
        cur = self._conn.execute(
            "DELETE FROM records WHERE ttl_s IS NOT NULL AND (created_at + ttl_s) <= ?",
            (now,),
        )
        return cur.rowcount

    async def aclose(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._conn.close)
