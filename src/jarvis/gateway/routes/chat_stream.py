"""WebSocket /chat/stream — exécute un cycle d'agent en streamant les events.

Protocole :
- Le client se connecte avec ``?intent=...&session_id=...&max_iterations=...``.
- Le serveur ouvre l'event bus, lance le graphe dans une tâche, et stream
  chaque event sous forme de message JSON.
- Quand le cycle termine, le serveur envoie un dernier event ``done`` puis
  ferme la connexion.
- Si une confirmation est requise, l'event ``confirmation_required`` est
  émis puis l'event ``done`` avec ``status=confirmation_required`` et un
  ``resume_token``. Le client reprend via POST /chat/confirm.

Format des messages : JSON-stringifié des Pydantic events. Chaque ligne
est un event indépendant.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from jarvis.orchestrator.event_bus import EventBus
from jarvis.orchestrator.events import (
    CycleStartedEvent,
    DoneEvent,
    ErrorEvent,
)
from jarvis.orchestrator.state import AgentState

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat-stream"])


@router.websocket("/chat/stream")
async def chat_stream(
    websocket: WebSocket,
    intent: str = Query(..., min_length=1, max_length=10_000),
    session_id: str | None = Query(default=None),
    max_iterations: int = Query(default=5, ge=1, le=20),
) -> None:
    """Stream un cycle d'agent via WebSocket.

    Le client se connecte, reçoit les events au fil de l'eau, et la
    connexion se ferme automatiquement à la fin du cycle.
    """
    await websocket.accept()

    app_state = websocket.app.state.app_state
    session = app_state.sessions.get_or_create(session_id)

    # Détecter le contexte (local/remote) côté WS — le middleware HTTP
    # ne s'applique pas aux WS, donc on lit l'IP cliente directement.
    from jarvis.gateway.auth_middleware import is_local_address
    from jarvis.platform.permissions import RequestContext

    client_host = websocket.client.host if websocket.client else None
    request_context = (
        RequestContext.LOCAL
        if is_local_address(client_host)
        else RequestContext.REMOTE
    )

    # Note : l'auth WS n'est pas faite ici au MVP — voir étape future.
    # En l'état, le WS streaming n'est sécurisé qu'en local (127.0.0.1)
    # ou derrière un reverse proxy authentifié.

    # Bus dédié à ce cycle
    bus = EventBus(maxsize=128)

    # On construit un Deps avec le bus — c'est ce qui active l'émission
    from jarvis.orchestrator.deps import Deps
    from jarvis.orchestrator.graph import build_graph

    deps = Deps(
        registry=app_state.registry,
        router=app_state.router,
        memory=app_state.memory,
        session=session,
        settings=app_state.settings,
        browser=app_state.browser,
        desktop=app_state.desktop,
        screen_observer=app_state.screen_observer,
        event_bus=bus,
        request_context=request_context,
    )
    graph = build_graph(deps)

    initial = AgentState(
        intent=intent,
        session_id=session.session_id,
        max_iterations=max_iterations,
    )

    # Envoie un event d'ouverture pour confirmer la session
    started = CycleStartedEvent(
        session_id=session.session_id,
        intent=intent,
        iteration=0,
    )
    try:
        await websocket.send_json(_event_to_dict(started))
    except WebSocketDisconnect:
        return

    # Tâche d'exécution : invoke + close bus à la fin
    final_state: dict[str, Any] | None = None
    invoke_error: Exception | None = None

    async def _run_graph() -> None:
        nonlocal final_state, invoke_error
        try:
            final_state = await graph.ainvoke(initial)
        except Exception as e:  # noqa: BLE001
            invoke_error = e
            logger.exception("graph.ainvoke failed in WS")
        finally:
            await bus.close()

    invoke_task = asyncio.create_task(_run_graph())

    try:
        async for event in bus:
            try:
                await websocket.send_json(_event_to_dict(event))
            except WebSocketDisconnect:
                logger.info("client WS disconnected mid-stream")
                # On laisse le cycle se terminer côté serveur (l'agent
                # peut être au milieu d'une action atomique). Le bus
                # va simplement drop les events suivants après close.
                return
    finally:
        # On attend que le graphe finisse, dans tous les cas
        await invoke_task

    # Construit et envoie l'event done final
    done_event = _build_done(invoke_error, final_state, session.session_id, app_state)
    try:
        await websocket.send_json(_event_to_dict(done_event))
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()


def _event_to_dict(event: Any) -> dict[str, Any]:
    """Sérialise un Pydantic event en dict JSON-safe."""
    return event.model_dump(mode="json")


def _build_done(
    error: Exception | None,
    final_state: dict[str, Any] | None,
    session_id: str,
    app_state: Any,
) -> Any:
    """Construit l'event done final selon ce qui s'est passé."""
    if error is not None:
        return DoneEvent(
            session_id=session_id,
            status="failed",
            final_answer=f"Erreur : {type(error).__name__}: {error}",
        )

    if final_state is None:
        return DoneEvent(
            session_id=session_id,
            status="failed",
            final_answer="Aucun état final (cycle interrompu).",
        )

    # Pending confirmation ?
    pending = final_state.get("confirmation_pending")
    if pending is not None:
        # Stocke le state pour reprise via /chat/confirm classique
        from jarvis.orchestrator.state import AgentState
        state_obj = AgentState.model_validate(final_state)
        token = app_state.sessions.store_pending(
            session_id, state_obj.model_dump()
        )
        return DoneEvent(
            session_id=session_id,
            status="confirmation_required",
            resume_token=token,
            iterations=final_state.get("iteration", 0),
        )

    # Done normal
    final_answer = final_state.get("final_answer")
    verification = final_state.get("verification")
    errors = final_state.get("errors", [])
    if verification is not None and verification.is_satisfactory:
        status = "completed"
    elif final_answer and not errors:
        status = "completed"
    else:
        status = "failed"

    return DoneEvent(
        session_id=session_id,
        status=status,  # type: ignore[arg-type]
        final_answer=final_answer,
        iterations=final_state.get("iteration", 0),
    )
