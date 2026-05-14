"""Routes /memory — recherche et gestion de la mémoire."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from jarvis.capabilities.memory.base import MemoryQuery
from jarvis.gateway.schemas import MemoryHitInfo, MemorySearchResponse

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get("/search", response_model=MemorySearchResponse)
async def search(
    request: Request,
    query: str = Query(default="", max_length=2000),
    tags: list[str] = Query(default_factory=list),
    limit: int = Query(default=10, ge=1, le=100),
    session_id: str | None = Query(default=None),
) -> MemorySearchResponse:
    """Recherche dans la mémoire (substring + filtres)."""
    app_state = request.app.state.app_state
    hits = await app_state.memory.search(
        MemoryQuery(
            text=query or None,
            tags=tags,
            session_id=session_id,
            limit=limit,
        )
    )
    return MemorySearchResponse(
        hits=[
            MemoryHitInfo(
                id=h.record.id,
                content=h.record.content,
                score=h.score,
                tags=h.record.tags,
                importance=h.record.importance,
                created_at=h.record.created_at,
            )
            for h in hits
        ],
        count=len(hits),
    )


@router.delete("/{record_id}")
async def delete_record(request: Request, record_id: str) -> dict[str, bool]:
    """Supprime un record mémoire."""
    app_state = request.app.state.app_state
    deleted = await app_state.memory.delete(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Record introuvable")
    return {"deleted": True}
