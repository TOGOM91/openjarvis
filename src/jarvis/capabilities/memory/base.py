"""Interface unifiée de la mémoire.

Trois types de mémoire, trois usages distincts :

- **Working** (volatile, RAM) : contexte de la session en cours. Persiste
  uniquement le temps d'une session.
- **Episodic** (SQLite) : historique structuré des conversations et actions.
  Requêtable par session_id, type, plage de temps.
- **Semantic** (ChromaDB) : faits, préférences, documents indexés
  vectoriellement pour le RAG.

Toutes partagent la même interface ``MemoryStore`` — l'orchestrateur consomme
``MemoryStore`` sans savoir quel backend tourne derrière. Cela permet de
swapper SQLite→Postgres, ChromaDB→Qdrant, etc., sans toucher au reste.

Convention :
- Tous les records ont un ``id`` unique (auto-généré si absent).
- ``ttl_s`` : temps de vie en secondes, None = permanent.
- ``importance`` : float 0..1, sert à prioriser lors du recall (et au cleanup
  agressif pour faire de la place).
- ``tags`` : list[str], pour filtrer (ex: ["preference", "code"]).
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Schéma de record
# ---------------------------------------------------------------------------


class MemoryRecord(BaseModel):
    """Une unité de mémoire."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:16]}")
    # Contenu textuel libre. Pour les records "structurés", utiliser ``data``
    # en parallèle (ex: content = résumé lisible, data = JSON détaillé).
    content: str
    # Données structurées attachées au record. JSON-sérialisable.
    data: dict[str, Any] = Field(default_factory=dict)
    # Tags libres pour filtrage rapide. Ex: ["preference"], ["task_outcome"].
    tags: list[str] = Field(default_factory=list)
    # Session source. Permet de scinder mémoire par utilisateur/conversation.
    session_id: str | None = None
    # Création (epoch seconds, UTC).
    created_at: float = Field(default_factory=time.time)
    # TTL en secondes. None = permanent. Le store appliquera au cleanup.
    ttl_s: float | None = None
    # Importance 0..1. Sert à prioriser et à survivre aux cleanups.
    importance: float = Field(default=0.5, ge=0.0, le=1.0)

    def is_expired(self, now: float | None = None) -> bool:
        if self.ttl_s is None:
            return False
        now = now if now is not None else time.time()
        return now > (self.created_at + self.ttl_s)


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class MemoryQuery(BaseModel):
    """Requête de recall générique.

    Les différents stores supportent différents sous-ensembles :
    - ``text``       : pertinent uniquement pour semantic (recherche vectorielle).
    - ``tags``       : tous les stores (filtrage strict).
    - ``session_id`` : tous (filtrage strict).
    - ``limit``      : tous (cap des résultats).
    - ``min_importance`` : tous.
    """

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    tags: list[str] = Field(default_factory=list)
    session_id: str | None = None
    limit: int = Field(default=10, ge=1, le=200)
    min_importance: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Résultat de recall avec score
# ---------------------------------------------------------------------------


class MemoryHit(BaseModel):
    """Un record retourné par un recall, avec un score de pertinence."""

    model_config = ConfigDict(extra="forbid")

    record: MemoryRecord
    # Score 0..1 : 1 = très pertinent, 0 = à peine.
    # Pour working/episodic, c'est typiquement 1.0 (recall exact ou récence).
    # Pour semantic, c'est la similarité cosine normalisée.
    score: float = 1.0


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


class MemoryStore(ABC):
    """Contrat stable pour tout store de mémoire."""

    @abstractmethod
    async def write(self, record: MemoryRecord) -> str:
        """Persiste un record. Retourne son id (généré si absent).

        Si un record du même id existe, il est *remplacé* (upsert).
        """

    @abstractmethod
    async def read(self, record_id: str) -> MemoryRecord | None:
        """Récupère un record par id. None si introuvable ou expiré."""

    @abstractmethod
    async def search(self, query: MemoryQuery) -> list[MemoryHit]:
        """Recherche selon la requête. Filtre les expirés."""

    @abstractmethod
    async def delete(self, record_id: str) -> bool:
        """Supprime un record. Retourne True si effectivement supprimé."""

    @abstractmethod
    async def count(self) -> int:
        """Nombre de records non expirés. Pour debug/monitoring."""

    async def cleanup_expired(self) -> int:
        """Supprime physiquement les records expirés. Retourne le nombre
        supprimé. Implémentation par défaut : itère via search + delete.
        Les implémentations spécifiques peuvent faire mieux (DELETE SQL
        en une requête).
        """
        return 0

    async def aclose(self) -> None:
        """Ferme les ressources. Override si nécessaire."""
        return None
