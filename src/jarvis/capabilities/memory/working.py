"""Working memory — in-memory, volatile, session-scoped.

Usage : contexte de la session courante. Stocke les observations récentes,
les résultats d'actions, les notes intermédiaires du planner.

Caractéristiques :
- Stockage RAM uniquement, perdu à la fin de la session.
- Eviction LRU quand on atteint ``max_size`` — les records les moins
  récemment accédés sont évincés en premier.
- Les records avec ``importance >= protected_importance`` (défaut 0.9) sont
  *jamais* évincés par LRU. Ils ne disparaissent qu'à l'expiration TTL ou
  à un ``delete()`` explicite.
- Thread-safe via ``asyncio.Lock`` (multiple corotines OK).

Convention : la "récence d'accès" est mise à jour à chaque ``read``,
``search`` qui matche, et ``write``.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict

from jarvis.capabilities.memory.base import (
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)


class WorkingMemory(MemoryStore):
    """Stockage en RAM, LRU, thread-safe (asyncio)."""

    def __init__(
        self,
        max_size: int = 1000,
        protected_importance: float = 0.9,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size doit être >= 1")
        self.max_size = max_size
        self.protected_importance = protected_importance
        # OrderedDict pour l'ordre LRU (le plus récent en queue)
        self._records: OrderedDict[str, MemoryRecord] = OrderedDict()
        self._lock = asyncio.Lock()

    # ---------------------- Écriture --------------------------------------
    async def write(self, record: MemoryRecord) -> str:
        async with self._lock:
            if record.id in self._records:
                self._records.pop(record.id)
            self._records[record.id] = record
            self._evict_if_needed_locked()
            return record.id

    # ---------------------- Lecture exacte --------------------------------
    async def read(self, record_id: str) -> MemoryRecord | None:
        async with self._lock:
            r = self._records.get(record_id)
            if r is None:
                return None
            if r.is_expired():
                self._records.pop(record_id, None)
                return None
            # Touch (move to end = MRU)
            self._records.move_to_end(record_id)
            return r

    # ---------------------- Recherche -------------------------------------
    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        """Filtrage par tags / session / importance. Pas de recherche
        textuelle ici — utiliser ``SemanticMemory`` pour ça.

        Si ``query.text`` est fourni, on fait une recherche substring
        case-insensitive sur ``record.content`` — c'est primitif mais
        utile en dev/debug. Le scoring est binaire (match/pas match).
        """
        now = time.time()
        hits: list[MemoryHit] = []
        expired_ids: list[str] = []

        async with self._lock:
            # Itération sur copie pour pouvoir modifier
            for rid, r in list(self._records.items()):
                if r.is_expired(now):
                    expired_ids.append(rid)
                    continue
                if query.session_id and r.session_id != query.session_id:
                    continue
                if query.tags and not set(query.tags).issubset(set(r.tags)):
                    continue
                if r.importance < query.min_importance:
                    continue
                if query.text:
                    if query.text.lower() not in r.content.lower():
                        continue
                hits.append(MemoryHit(record=r, score=1.0))

            # Cleanup des expirés détectés
            for eid in expired_ids:
                self._records.pop(eid, None)

            # Tri : importance décroissante puis création décroissante (récent d'abord)
            hits.sort(key=lambda h: (-h.record.importance, -h.record.created_at))
            hits = hits[: query.limit]

            # Touch les records retournés (MRU)
            for h in hits:
                self._records.move_to_end(h.record.id)

        return hits

    # ---------------------- Suppression -----------------------------------
    async def delete(self, record_id: str) -> bool:
        async with self._lock:
            return self._records.pop(record_id, None) is not None

    async def count(self) -> int:
        # On compte les non-expirés pour cohérence avec l'interface
        now = time.time()
        async with self._lock:
            return sum(1 for r in self._records.values() if not r.is_expired(now))

    async def cleanup_expired(self) -> int:
        now = time.time()
        async with self._lock:
            expired = [rid for rid, r in self._records.items() if r.is_expired(now)]
            for rid in expired:
                self._records.pop(rid, None)
            return len(expired)

    # ---------------------- Eviction --------------------------------------
    def _evict_if_needed_locked(self) -> None:
        """Eviction LRU. Doit être appelé sous le lock."""
        if len(self._records) <= self.max_size:
            return
        # On évince les non-protégés en commençant par le moins récent.
        # On itère sur une copie pour pouvoir pop.
        for rid, r in list(self._records.items()):
            if len(self._records) <= self.max_size:
                break
            if r.importance >= self.protected_importance:
                continue
            self._records.pop(rid, None)
        # Si après ça on est toujours au-dessus de la limite, c'est qu'on a
        # trop de protégés — on tolère le dépassement (volontaire :
        # mieux vaut garder de la mémoire critique que la perdre).
