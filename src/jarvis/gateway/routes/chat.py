"""Routes /chat — point d'entrée principal de l'API."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from jarvis.gateway.schemas import (
    ActionSummary,
    ChatRequest,
    ChatResponse,
    ConfirmRequest,
    ConfirmationPayload,
)
from jarvis.gateway.session_manager import ResumeTokenExpired

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Lance un cycle d'agent.

    Trois retours possibles :
    - completed       : tâche terminée, ``final_answer`` rempli.
    - confirmation_required : tool dangereux à confirmer, ``resume_token`` fourni.
    - failed          : tâche non terminée (max iterations, erreur).
    """
    app_state = request.app.state.app_state
    session = app_state.sessions.get_or_create(payload.session_id)
    request_context = getattr(request.state, "context", None)
    if payload.use_dispatcher and app_state.build_meta_graph_for is not None:
        graph = app_state.build_meta_graph_for(
            session, request_context=request_context
        )
    else:
        graph = app_state.build_graph_for(session, request_context=request_context)

    # State initial
    from jarvis.orchestrator.state import AgentState
    initial = AgentState(
        intent=payload.intent,
        session_id=session.session_id,
        max_iterations=payload.max_iterations,
    )

    try:
        final = await graph.ainvoke(initial)
    except Exception as e:  # noqa: BLE001
        logger.exception("graph.ainvoke failed for session %s", session.session_id)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur agent : {type(e).__name__}: {e}",
        ) from e

    return _build_response(app_state, session.session_id, final)


@router.post("/confirm", response_model=ChatResponse)
async def chat_confirm(payload: ConfirmRequest, request: Request) -> ChatResponse:
    """Reprend un cycle suspendu après réponse à la confirmation."""
    app_state = request.app.state.app_state
    try:
        pending = app_state.sessions.pop_pending(payload.resume_token)
    except ResumeTokenExpired as e:
        raise HTTPException(status_code=410, detail=e.message) from e

    session = app_state.sessions.get_or_create(pending.session_id)
    request_context = getattr(request.state, "context", None)

    # On injecte la décision dans le state et on relance
    state_dict = dict(pending.state)
    state_dict["confirmation_decision"] = payload.decision
    # On efface le confirmation_pending pour que validate accepte/refuse proprement
    state_dict["confirmation_pending"] = None
    state_dict["done"] = False  # important : on a marqué done à la pause précédente

    graph = app_state.build_graph_for(session, request_context=request_context)

    # On reprend le graphe en repartant du nœud validate via une nouvelle
    # invocation. Le state porte ``confirmation_decision`` qui sera lu par
    # validate_node.
    from jarvis.orchestrator.state import AgentState
    try:
        resumed = AgentState.model_validate(state_dict)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"State suspendu invalide : {e}",
        ) from e

    try:
        final = await graph.ainvoke(resumed)
    except Exception as e:  # noqa: BLE001
        logger.exception("graph resume failed")
        raise HTTPException(
            status_code=500,
            detail=f"Erreur reprise : {type(e).__name__}: {e}",
        ) from e

    return _build_response(app_state, session.session_id, final)


def _build_response(
    app_state: Any, session_id: str, final: dict[str, Any]
) -> ChatResponse:
    """Convertit le state final en ChatResponse."""
    actions = [
        ActionSummary(
            tool=ar.tool,
            success=ar.success,
            summary=ar.summary,
            error=ar.error,
            duration_s=ar.duration_s,
        )
        for ar in final.get("action_results", [])
    ]
    errors = [
        f"{e.node}: {e.type}: {e.message}"
        for e in final.get("errors", [])
    ]
    iterations = final.get("iteration", 0)

    pending = final.get("confirmation_pending")
    if pending is not None:
        # On stocke le state pour reprise
        # final est un dict (LangGraph retourne dict), on le sérialise via AgentState
        from jarvis.orchestrator.state import AgentState
        state_obj = AgentState.model_validate(final)
        token = app_state.sessions.store_pending(
            session_id, state_obj.model_dump()
        )
        return ChatResponse(
            status="confirmation_required",
            session_id=session_id,
            actions=actions,
            iterations=iterations,
            resume_token=token,
            confirmation=ConfirmationPayload(
                tool=pending.tool,
                arguments=pending.arguments,
                reason=pending.reason,
                required_scopes=pending.required_scopes,
            ),
            errors=errors,
        )

    # Sinon : completed ou failed
    final_answer = final.get("final_answer")
    verification = final.get("verification")
    if verification is not None and verification.is_satisfactory:
        status = "completed"
    elif final_answer:
        # On a une réponse même non satisfaisante (ex: permission denied)
        status = "completed" if not errors else "failed"
    else:
        status = "failed"

    return ChatResponse(
        status=status,  # type: ignore[arg-type]
        session_id=session_id,
        final_answer=final_answer,
        actions=actions,
        iterations=iterations,
        errors=errors,
    )
