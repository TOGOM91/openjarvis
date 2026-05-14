"""Nœud verify — le critic juge l'exécution du plan.

Rôle : interroger un LLM (potentiellement différent du planner) pour
évaluer si l'intent a été satisfait par les action_results obtenus.

Sortie attendue (JSON) :
    {
      "is_satisfactory": true | false,
      "score": 0.0..1.0,
      "rationale": "...",
      "suggested_next": "..." | null
    }

Si non satisfaisant ET ``iteration < max_iterations`` : le graphe boucle
vers le plan_node, qui recevra le feedback du critic via state.verification.
Si satisfaisant : on passe à remember puis à la fin.

En cas d'échec de parsing du critic, on adopte une politique conservatrice :
on retourne ``is_satisfactory=False`` avec un score 0.5 pour permettre un
replan, plutôt que de fausser une satisfaction.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.adapters.llm.base import GenerationOptions, Message
from jarvis.cognition.router import TaskType
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.prompts import (
    CRITIC_SYSTEM,
    build_critic_user_prompt,
)
from jarvis.orchestrator.state import AgentState, ErrorRecord, Verification

logger = logging.getLogger(__name__)


async def verify_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Appelle le critic et produit une Verification."""
    plan_summary = _summarize_plan(state)
    action_results_payload = [
        {
            "tool": ar.tool,
            "success": ar.success,
            "summary": ar.summary,
            "error": ar.error,
        }
        for ar in state.action_results
    ]

    user_prompt = build_critic_user_prompt(
        intent=state.intent,
        plan_summary=plan_summary,
        action_results=action_results_payload,
    )

    try:
        result = await deps.router.invoke(
            TaskType.CRITIC,
            [
                Message.system(CRITIC_SYSTEM),
                Message.user(user_prompt),
            ],
            options=GenerationOptions(response_format="json"),
        )
    except Exception as e:  # noqa: BLE001
        return {
            "errors": [
                ErrorRecord(
                    node="verify",
                    type=type(e).__name__,
                    message=f"critic LLM failed: {e}",
                )
            ],
            # On crée quand même une verification permissive pour ne pas bloquer
            "verification": Verification(
                is_satisfactory=False,
                score=0.0,
                rationale=f"Critic indisponible : {e}",
                suggested_next="Critic non disponible — examiner les logs.",
            ),
        }

    raw = result.response.content.strip()
    # Même nettoyage que le planner (Qwen3 think, markdown fences, etc.)
    from jarvis.orchestrator.nodes.plan import _extract_json_payload
    raw = _extract_json_payload(raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("verify_node : JSON critic invalide, fallback conservateur")
        return {
            "verification": Verification(
                is_satisfactory=False,
                score=0.5,
                rationale=f"Critic a produit un JSON invalide : {raw[:200]}",
                suggested_next="Le critic n'a pas pu juger — replan recommandé.",
            ),
            "errors": [
                ErrorRecord(
                    node="verify",
                    type="JSONDecodeError",
                    message="critic produced invalid JSON",
                    context={"preview": raw[:300]},
                )
            ],
        }

    if not isinstance(parsed, dict):
        return _fallback_verification(
            "critic JSON n'est pas un objet", raw
        )

    is_sat = bool(parsed.get("is_satisfactory", False))
    score_raw = parsed.get("score", 0.0)
    try:
        score = float(score_raw)
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(1.0, score))
    rationale = str(parsed.get("rationale", ""))
    suggested = parsed.get("suggested_next")
    if suggested is not None:
        suggested = str(suggested)

    verification = Verification(
        is_satisfactory=is_sat,
        score=score,
        rationale=rationale,
        suggested_next=suggested,
    )

    logger.info(
        "verify_node : satisfactory=%s score=%.2f (iteration=%d)",
        verification.is_satisfactory,
        verification.score,
        state.iteration,
    )

    # Émission event verification
    if deps.event_bus is not None:
        from jarvis.orchestrator.events import VerificationEvent
        await deps.event_bus.emit(
            VerificationEvent(
                session_id=state.session_id,
                is_satisfactory=verification.is_satisfactory,
                score=verification.score,
                rationale=verification.rationale,
                suggested_next=verification.suggested_next,
            )
        )

    return {"verification": verification}


def _summarize_plan(state: AgentState) -> str:
    if not state.plan:
        return "(aucun plan)"
    lines = []
    for i, s in enumerate(state.plan):
        prefix = "→" if i == state.current_step - 1 else " "
        lines.append(f"{prefix} {i+1}. {s.tool}({list(s.arguments.keys())}) — {s.rationale[:80]}")
    return "\n".join(lines)


def _fallback_verification(reason: str, raw: str) -> dict[str, Any]:
    return {
        "verification": Verification(
            is_satisfactory=False,
            score=0.5,
            rationale=reason,
            suggested_next="Critic indisponible — replan ou abandon.",
        ),
        "errors": [
            ErrorRecord(
                node="verify",
                type="CriticFormatError",
                message=reason,
                context={"preview": raw[:300]},
            )
        ],
    }
