"""Mémoire unifiée — working, episodic, semantic.

Trois backends, une interface (``MemoryStore``). L'orchestrateur consomme
l'interface, pas les implémentations concrètes.
"""

from jarvis.capabilities.memory.base import (
    MemoryHit,
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)
from jarvis.capabilities.memory.working import WorkingMemory

__all__ = [
    "MemoryRecord",
    "MemoryQuery",
    "MemoryHit",
    "MemoryStore",
    "WorkingMemory",
]
