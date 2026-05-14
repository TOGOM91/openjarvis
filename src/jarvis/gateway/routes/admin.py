"""Routes admin — health, sessions."""

from __future__ import annotations

from fastapi import APIRouter, Request

from jarvis import __version__
from jarvis.gateway.schemas import (
    HealthResponse,
    SessionInfo,
    SessionsResponse,
)

router = APIRouter(tags=["admin"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Healthcheck pour monitoring."""
    app_state = request.app.state.app_state
    llm_ok = False
    try:
        llm_ok = await app_state.llm_client.health_check()
    except Exception:  # noqa: BLE001
        llm_ok = False

    status = "ok" if llm_ok else "degraded"
    return HealthResponse(
        status=status,  # type: ignore[arg-type]
        version=__version__,
        llm_available=llm_ok,
        tools_count=len(app_state.registry.list_tools()),
        memory_count=await app_state.memory.count(),
    )


@router.get("/sessions", response_model=SessionsResponse)
async def list_sessions(request: Request) -> SessionsResponse:
    """Liste les sessions en cours."""
    app_state = request.app.state.app_state
    sessions_info = []
    for sess in app_state.sessions.list_sessions():
        sessions_info.append(
            SessionInfo(
                session_id=sess.session_id,
                role=sess.role,
                has_pending_resume=app_state.sessions.has_pending_for(
                    sess.session_id
                ),
                active_scopes=sorted(sess.active_scopes()),
            )
        )
    return SessionsResponse(sessions=sessions_info)


@router.get("/agents")
async def list_agents(request: Request) -> dict:
    """Liste les sub-agents disponibles pour le dispatcher."""
    app_state = request.app.state.app_state
    if app_state.agent_registry is None:
        return {"agents": []}
    return {"agents": app_state.agent_registry.list_specs()}
