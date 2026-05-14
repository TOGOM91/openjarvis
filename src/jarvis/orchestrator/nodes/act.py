"""Nœud act — exécute l'étape courante via le tool registry.

Rôle : appeler ``registry.execute(tool, args, session, confirmed=True)``,
récupérer le ``ToolResult``, le convertir en ``ActionRecord``, et avancer
``current_step``.

Le ``confirmed=True`` n'est passé que si la confirmation a été obtenue —
ce qui est le cas par construction si on arrive ici (validate aurait
sinon arrêté ou demandé confirmation).

Le ``ToolContext`` est construit ici (pas dans le registry directement)
pour injecter aussi le ``memory_store`` dans ``extras`` — sinon les tools
``remember``/``recall`` ne fonctionneraient pas.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.capabilities.tools.base import ToolContext, execute_tool_func
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.state import (
    ActionRecord,
    AgentState,
    ErrorRecord,
)

logger = logging.getLogger(__name__)


async def act_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Exécute l'étape courante."""
    if not state.plan or state.current_step >= len(state.plan):
        return {"done": True}

    step = state.plan[state.current_step]

    # Récupérer le tool
    try:
        tool_obj = deps.registry.get(step.tool)
    except Exception as e:  # noqa: BLE001
        return {
            "errors": [
                ErrorRecord(
                    node="act",
                    type=type(e).__name__,
                    message=str(e),
                    context={"step_id": step.id, "tool": step.tool},
                )
            ],
            "current_step": state.current_step + 1,
        }

    # On contourne ici registry.execute pour pouvoir injecter memory_store
    # dans le ctx.extras. Une autre approche serait d'étendre registry avec
    # un paramètre extras=... mais on garde l'API registry simple.
    # On audite manuellement via le logger interne du registry.
    ctx = ToolContext(
        session=deps.session,
        audit=deps.registry.audit,
        settings=deps.settings,
        sandbox=deps.registry.sandbox,
        call_id=f"orch_{step.id}",
        extras=_build_extras(deps),
    )

    # Émission step_started si bus dispo
    if deps.event_bus is not None:
        from jarvis.orchestrator.events import StepStartedEvent
        await deps.event_bus.emit(
            StepStartedEvent(
                session_id=state.session_id,
                step_id=step.id,
                tool=step.tool,
                index=state.current_step,
            )
        )

    # Audit start via le registry (réutilise sa logique)
    deps.registry._audit_start(  # type: ignore[attr-defined]
        step.tool, step.arguments, deps.session, ctx.call_id
    )

    # Vérification permissions explicite (on est passé par validate, mais
    # une double-vérification ne coûte rien et garantit l'invariant).
    try:
        deps.registry._enforce_permissions(  # type: ignore[attr-defined]
            tool_obj, deps.session, confirmed=True, call_id=ctx.call_id
        )
    except Exception as e:  # noqa: BLE001 — PermissionDenied attendu
        record = ActionRecord(
            step_id=step.id,
            tool=step.tool,
            arguments=step.arguments,
            success=False,
            error=str(e),
            error_type=type(e).__name__,
        )
        return {
            "action_results": [record],
            "current_step": state.current_step + 1,
        }

    # Exécution
    result = await execute_tool_func(tool_obj, step.arguments, ctx=ctx)
    deps.registry._audit_end(  # type: ignore[attr-defined]
        step.tool, deps.session, ctx.call_id, result
    )

    summary = _summarize_result(result.data, max_chars=300)
    record = ActionRecord(
        step_id=step.id,
        tool=step.tool,
        arguments=step.arguments,
        success=result.success,
        summary=summary,
        error=result.error,
        error_type=result.error_type,
        duration_s=result.duration_s,
    )

    logger.info(
        "act_node : step %d/%d tool=%s success=%s",
        state.current_step + 1,
        len(state.plan),
        step.tool,
        result.success,
    )

    # Émission step_completed
    if deps.event_bus is not None:
        from jarvis.orchestrator.events import StepCompletedEvent
        await deps.event_bus.emit(
            StepCompletedEvent(
                session_id=state.session_id,
                step_id=step.id,
                tool=step.tool,
                success=result.success,
                summary=summary,
                error=result.error,
                duration_s=result.duration_s,
            )
        )

    return {
        "action_results": [record],
        "current_step": state.current_step + 1,
    }


def _summarize_result(data: Any, max_chars: int = 300) -> str:
    """Crée un résumé textuel court d'un payload pour mise en state."""
    if data is None:
        return ""
    if isinstance(data, str):
        return data[:max_chars] + ("…" if len(data) > max_chars else "")
    if isinstance(data, list):
        return f"liste de {len(data)} éléments"
    if isinstance(data, dict):
        return f"dict avec clés : {', '.join(list(data.keys())[:5])}"
    text = str(data)
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def _build_extras(deps: Deps) -> dict[str, Any]:
    """Construit le dict ``ctx.extras`` à partir des ressources optionnelles
    de Deps. Seuls les adapters non-None sont injectés — un tool qui en a
    besoin et n'en trouve pas retournera une erreur claire."""
    extras: dict[str, Any] = {}
    if deps.memory is not None:
        extras["memory_store"] = deps.memory
    if deps.browser is not None:
        extras["browser"] = deps.browser
    if deps.desktop is not None:
        extras["desktop"] = deps.desktop
    if deps.screen_observer is not None:
        extras["screen_observer"] = deps.screen_observer
    return extras
