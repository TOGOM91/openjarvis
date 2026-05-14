"""Mémoire composite : RAM (rapide) + SQLite (persistante).

Stratégie write-through :
- Toute écriture va dans les deux backends.
- Les lectures tentent d'abord la RAM, fallback SQLite.
- Les searches interrogent SQLite (source de vérité) car la RAM peut être
  partielle.
- Au démarrage, on ne précharge PAS la RAM (lazy). Si on veut le faire,
  on appellera ``warm_up()``.

C'est ce qu'il faut pour un Jarvis personnel : tu peux redémarrer la
gateway, tes ``remember()`` sont toujours là.
"""

from __future__ import annotations

import logging

from jarvis.capabilities.memory.base import (
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)

logger = logging.getLogger(__name__)


class CompositeMemory(MemoryStore):
    """Wrap deux backends. Tous les writes vont dans les deux. Les reads/searches
    privilégient SQLite (persistance) avec un cache RAM accéléré."""

    def __init__(self, fast: MemoryStore, persistent: MemoryStore) -> None:
        self.fast = fast
        self.persistent = persistent

    async def write(self, record: MemoryRecord) -> str:
        rid = await self.persistent.write(record)
        try:
            await self.fast.write(record)
        except Exception:
            logger.exception("fast memory write failed (continuing)")
        return rid

    async def read(self, record_id: str) -> MemoryRecord | None:
        try:
            r = await self.fast.read(record_id)
            if r is not None:
                return r
        except Exception:
            pass
        return await self.persistent.read(record_id)

    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        return await self.persistent.search(query)

    async def delete(self, record_id: str) -> bool:
        ok_persist = await self.persistent.delete(record_id)
        try:
            await self.fast.delete(record_id)
        except Exception:
            pass
        return ok_persist

    async def count(self) -> int:
        return await self.persistent.count()

    async def cleanup_expired(self) -> int:
        n = await self.persistent.cleanup_expired()
        try:
            await self.fast.cleanup_expired()
        except Exception:
            pass
        return n

    async def aclose(self) -> None:
        for s in (self.fast, self.persistent):
            try:
                await s.aclose()
            except Exception:
                logger.exception("close failed")
