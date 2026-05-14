"""Tools de mémoire exposés à l'agent.

Trois tools simples :
- ``remember(content, tags, importance)`` : écrit un fait en mémoire.
- ``recall(query, tags, limit)`` : recherche en mémoire (semantic + episodic).
- ``forget(record_id)`` : supprime un record.

La store concrète est injectée via ``ToolContext.extras["memory_store"]``,
ce qui permet à l'orchestrateur de choisir quelle couche (working /
episodic / semantic) reçoit l'écriture, et même de combiner plusieurs.

Pour le MVP : un seul store est suffisant (working ou semantic au choix).
À terme, l'orchestrateur écrira en parallèle dans plusieurs stores selon
des règles (faits importants → semantic + episodic, observations
volatiles → working uniquement).
"""

from __future__ import annotations

from jarvis.capabilities.memory.base import (
    MemoryQuery,
    MemoryRecord,
    MemoryStore,
)
from jarvis.capabilities.tools.base import (
    Tool,
    ToolContext,
    ToolResult,
    tool,
)
from jarvis.platform.permissions import Scopes


def _store_from_ctx(ctx: ToolContext) -> MemoryStore:
    """Récupère le MemoryStore injecté via ctx.extras.

    Convention : l'orchestrateur place le store sous la clé ``"memory_store"``.
    On peut imaginer ``"memory_working"`` / ``"memory_semantic"`` à terme
    pour cibler une couche spécifique.
    """
    store = ctx.extras.get("memory_store")
    if store is None or not isinstance(store, MemoryStore):
        raise RuntimeError(
            "Aucun memory_store dans ctx.extras. L'orchestrateur doit "
            "l'injecter au démarrage de la session."
        )
    return store


@tool(scopes=[Scopes.MEMORY_WRITE])
async def remember(
    content: str,
    ctx: ToolContext,
    tags: list[str] | None = None,
    importance: float = 0.5,
    ttl_s: float | None = None,
) -> ToolResult:
    """Écrit un fait ou une note en mémoire long terme.

    Args:
        content: contenu textuel à mémoriser.
        tags: étiquettes pour filtrer ultérieurement (ex: ["preference"]).
        importance: 0..1, influence la priorité au rappel et la résistance
            au cleanup. 0.7+ pour les choses importantes.
        ttl_s: durée de vie en secondes. None = permanent.
    """
    store = _store_from_ctx(ctx)
    record = MemoryRecord(
        content=content,
        tags=tags or [],
        session_id=getattr(ctx.session, "session_id", None),
        importance=importance,
        ttl_s=ttl_s,
    )
    rid = await store.write(record)
    return ToolResult.ok(
        data=rid,
        content_preview=content[:80],
        tags=tags or [],
        importance=importance,
    )


@tool(scopes=[Scopes.MEMORY_READ])
async def recall(
    query: str,
    ctx: ToolContext,
    tags: list[str] | None = None,
    limit: int = 5,
    min_importance: float = 0.0,
    session_scope: bool = False,
) -> ToolResult:
    """Recherche en mémoire.

    Args:
        query: question/recherche en langage naturel.
        tags: filtre strict — tous les tags listés doivent être présents.
        limit: nombre max de résultats.
        min_importance: filtre — seuls les records >= cette importance.
        session_scope: si True, ne cherche que dans la session courante.

    Returns:
        Liste de dicts {content, score, tags, importance, created_at, id}.
    """
    store = _store_from_ctx(ctx)
    session_id = (
        getattr(ctx.session, "session_id", None) if session_scope else None
    )
    q = MemoryQuery(
        text=query,
        tags=tags or [],
        session_id=session_id,
        limit=limit,
        min_importance=min_importance,
    )
    hits = await store.search(q)
    results = [
        {
            "id": h.record.id,
            "content": h.record.content,
            "score": round(h.score, 3),
            "tags": h.record.tags,
            "importance": h.record.importance,
            "created_at": h.record.created_at,
        }
        for h in hits
    ]
    return ToolResult.ok(data=results, count=len(results), query=query)


@tool(scopes=[Scopes.MEMORY_DELETE])
async def forget(record_id: str, ctx: ToolContext) -> ToolResult:
    """Supprime un record mémoire par son id.

    Args:
        record_id: identifiant du record (retourné par remember ou recall).
    """
    store = _store_from_ctx(ctx)
    deleted = await store.delete(record_id)
    if not deleted:
        return ToolResult.fail(
            f"Aucun record trouvé pour id : {record_id}",
            error_type="NotFound",
        )
    return ToolResult.ok(data=record_id)


def all_memory_tools() -> list[Tool]:
    return [remember, recall, forget]
