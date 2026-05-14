"""Nœud validate — pré-vérifie les permissions de l'étape courante.

Rôle : avant d'exécuter l'étape ``state.plan[state.current_step]``, on
demande au registry si la permission passe. Trois résultats possibles :

1. **ALLOW** : on passe directement à ``act``.
2. **ALLOW_WITH_CONFIRMATION** : on pose un ``ConfirmationRequest`` dans
   le state. Le graphe va déclencher un ``interrupt`` qui suspend
   l'exécution jusqu'à ce que l'utilisateur réponde.
3. **DENY** : on note l'erreur et on marque ``done=True`` pour terminer.

Note : pendant un replan après une confirmation acceptée, le state porte
``confirmation_decision == "accepted"``. On le détecte ici pour ne pas
redemander la même confirmation en boucle.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.state import (
    AgentState,
    ConfirmationRequest,
    ErrorRecord,
)

logger = logging.getLogger(__name__)


async def validate_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Vérifie les permissions de l'étape courante."""
    # Cas trivial : plan vide ou terminé → on laisse passer (l'edge décidera)
    if not state.plan or state.current_step >= len(state.plan):
        return {}

    step = state.plan[state.current_step]

    # Le tool existe-t-il ?
    try:
        tool_obj = deps.registry.get(step.tool)
    except Exception as e:  # noqa: BLE001
        return {
            "errors": [
                ErrorRecord(
                    node="validate",
                    type=type(e).__name__,
                    message=f"Tool inconnu '{step.tool}': {e}",
                    context={"step_id": step.id, "tool": step.tool},
                )
            ],
            "done": True,
        }

    # Pas de checker → on passe (mode test/dégradé)
    if deps.registry.checker is None or deps.session is None:
        return {}

    # Si la confirmation a déjà été accordée pour cette étape, on passe.
    if state.confirmation_decision == "accepted":
        return {"confirmation_decision": None, "confirmation_pending": None}

    # Si une confirmation a été rejetée, on abandonne le cycle proprement.
    if state.confirmation_decision == "rejected":
        return {
            "done": True,
            "final_answer": "Action refusée par l'utilisateur.",
            "confirmation_decision": None,
            "confirmation_pending": None,
        }

    # Vérification de permissions (avec contexte local/remote si fourni)
    from jarvis.platform.permissions import RequestContext as _RC
    ctx_request = deps.request_context or _RC.LOCAL
    check = deps.registry.checker.check(
        deps.session, tool_obj.scopes, context=ctx_request
    )
    if check.decision.value == "deny":
        return {
            "errors": [
                ErrorRecord(
                    node="validate",
                    type="PermissionDenied",
                    message=f"Scopes manquants pour '{step.tool}'",
                    context={
                        "tool": step.tool,
                        "missing": list(check.missing_scopes),
                    },
                )
            ],
            "done": True,
            "final_answer": (
                f"Impossible d'exécuter '{step.tool}' : scopes manquants "
                f"({', '.join(check.missing_scopes)}). "
                "Demander une élévation pour étendre les permissions."
            ),
        }

    if check.decision.value == "allow_with_confirmation" or tool_obj.requires_confirmation:
        # On pose une demande de confirmation. LangGraph interrompra le graphe
        # avant act_node grâce à l'edge conditionnel.
        req = ConfirmationRequest(
            step_id=step.id,
            tool=step.tool,
            arguments=step.arguments,
            reason=check.reason or "scope dangereux ou tool sensible",
            required_scopes=list(tool_obj.scopes),
        )

        if deps.event_bus is not None:
            from jarvis.orchestrator.events import ConfirmationRequiredEvent
            await deps.event_bus.emit(
                ConfirmationRequiredEvent(
                    session_id=state.session_id,
                    tool=req.tool,
                    arguments=req.arguments,
                    reason=req.reason,
                    required_scopes=req.required_scopes,
                )
            )

        return {
            "confirmation_pending": req,
            "confirmation_decision": "pending",
        }

    # ALLOW : on passe à act.
    return {}
