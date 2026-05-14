"""Bus d'événements minimal pour un cycle d'agent.

Une instance ``EventBus`` représente le canal d'émission pendant une
invocation. Les nœuds émettent via ``bus.emit(event)`` ; un consommateur
unique (la route WS) consomme via ``async for event in bus``.

Design :
- ``asyncio.Queue(maxsize=...)`` interne — c'est ça qui crée la
  backpressure : si le client ne consomme pas, l'émission bloque.
- Un seul consommateur supporté — c'est ce qu'il nous faut (une session,
  un client WS).
- ``close()`` ferme le canal. Après close, le consumer reçoit la sentinelle
  None et termine son ``async for``.
- ``EventBus`` est *facultatif* — les nœuds qui n'ont pas de bus n'émettent
  rien. On l'expose via ``Deps.event_bus`` (None par défaut).

Pourquoi pas un vrai pub/sub ? Parce qu'on n'en a pas besoin au MVP. Si
plus tard on veut multi-clients, on remplacera par un broadcast simple.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

logger = logging.getLogger(__name__)


class EventBus:
    """File d'événements typés pour un cycle d'agent.

    Args:
        maxsize: taille max de la queue. 0 = unbounded (déconseillé).
            128 = bon compromis : un cycle long peut produire 50+ events
            sans backpressure si le client est lent.
    """

    def __init__(self, maxsize: int = 128) -> None:
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize)
        self._closed = False

    async def emit(self, event: Any) -> None:
        """Pousse un event dans la queue.

        Si la queue est pleine ET qu'il y a un consommateur lent, on bloque.
        C'est volontaire (backpressure). Si on est closed, on jette
        silencieusement (l'agent peut continuer son cycle même si le client
        s'est déconnecté).
        """
        if self._closed:
            logger.debug("emit sur bus closed — event drop")
            return
        await self._queue.put(event)

    def emit_nowait(self, event: Any) -> bool:
        """Variante non-bloquante. Retourne False si la queue est pleine."""
        if self._closed:
            return False
        try:
            self._queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            logger.warning("event bus plein — event drop")
            return False

    async def close(self) -> None:
        """Signale la fin du flux. Idempotent."""
        if self._closed:
            return
        self._closed = True
        # Sentinelle pour réveiller un consumer en attente
        await self._queue.put(None)

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def __aiter__(self) -> AsyncIterator[Any]:
        """Itère sur les events jusqu'à ce que ``close()`` soit appelé."""
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event
