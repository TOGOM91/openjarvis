"""Nœud plan — décompose l'intent en plan d'actions via LLM.

Sortie attendue du LLM (JSON strict) :
    {
      "reasoning": "...",
      "steps": [
        {"tool": "...", "arguments": {...}, "rationale": "..."}
      ]
    }

Si le JSON est malformé, on lève une PlanningError remontée via ``errors``.
Le graphe peut alors décider de retry (max_iterations) ou abandonner.

Pour un replan (iteration > 0 et verification non satisfaisante), on injecte
le feedback du critic dans le prompt — c'est ce qui rend l'agent capable
d'apprendre de ses erreurs sur un même intent.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.adapters.llm.base import GenerationOptions, Message
from jarvis.cognition.router import TaskType
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.prompts import (
    PLANNER_SYSTEM,
    build_planner_user_prompt,
)
from jarvis.orchestrator.state import AgentState, ErrorRecord, PlanStep

logger = logging.getLogger(__name__)


async def plan_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Produit un plan via le LLM planner."""
    # Tools disponibles pour la session (filtrés par scopes)
    try:
        available_tools = deps.registry.llm_definitions(session=deps.session)
    except Exception as e:  # noqa: BLE001
        return _error("plan", e, "llm_definitions failed")

    # Feedback du critic si on est en replan
    previous_attempt = None
    if state.iteration > 0 and state.verification is not None:
        previous_attempt = {
            "score": state.verification.score,
            "rationale": state.verification.rationale,
            "suggested_next": state.verification.suggested_next,
        }

    user_prompt = build_planner_user_prompt(
        intent=state.intent,
        available_tools=available_tools,
        memory_context=state.memory_context,
        previous_attempt=previous_attempt,
    )

    raw_content = ""
    parsed = None
    last_err: Exception | None = None
    
    # Stratégie : 2 tentatives avec format JSON.
    # Si toujours KO après 2 essais, on construit un plan minimal de
    # secours qui appelle simplement `answer` (mieux qu'un crash).
    for attempt in range(2):
        try:
            result = await deps.router.invoke(
                TaskType.PLANNING,
                [
                    Message.system(PLANNER_SYSTEM),
                    Message.user(user_prompt),
                ],
                options=GenerationOptions(response_format="json"),
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue

        raw_content = result.response.content.strip()
        raw_content = _extract_json_payload(raw_content)
        if not raw_content:
            last_err = ValueError("LLM a retourné une réponse vide")
            continue
        try:
            parsed = json.loads(raw_content)
            break
        except json.JSONDecodeError as e:
            last_err = e
            logger.warning(
                "plan_node : JSON invalide tentative %d/2, preview=%s",
                attempt + 1, raw_content[:200],
            )
            continue

    if parsed is None:
        # Fallback gracieux : on construit un plan qui dit juste "answer"
        # avec l'intent original. Mieux que de planter complètement.
        logger.warning(
            "plan_node : 2 tentatives ratées, fallback vers answer direct. "
            "Dernière erreur: %s",
            last_err,
        )
        # Mais aussi on tague l'erreur pour visibilité
        return {
            "plan": [
                PlanStep(
                    tool="answer",
                    arguments={
                        "text": (
                            f"Je n'ai pas réussi à planifier cette tâche correctement "
                            f"(le modèle local a produit une réponse non-JSON). "
                            f"Essayez de reformuler votre demande, ou utilisez un modèle "
                            f"plus puissant (qwen3:14b)."
                        )
                    },
                    rationale="fallback plan answer après 2 tentatives ratées",
                )
            ],
            "reasoning_log": [
                f"plan fallback après 2 tentatives KO : {last_err}"
            ],
        }

    if not isinstance(parsed, dict) or "steps" not in parsed:
        return _error(
            "plan",
            ValueError("Format planner invalide"),
            "schéma JSON ne contient pas 'steps'",
            preview=raw_content[:300],
        )

    raw_steps = parsed.get("steps", [])
    if not isinstance(raw_steps, list):
        return _error(
            "plan",
            ValueError("steps n'est pas une liste"),
            "schéma JSON 'steps' n'est pas une liste",
        )

    plan: list[PlanStep] = []
    for i, raw in enumerate(raw_steps):
        if not isinstance(raw, dict):
            continue
        tool = raw.get("tool")
        if not tool or not isinstance(tool, str):
            continue
        args = raw.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        rationale = raw.get("rationale") or raw.get("reasoning") or ""
        plan.append(
            PlanStep(tool=tool, arguments=args, rationale=str(rationale))
        )

    logger.info(
        "plan_node : %d étapes (iteration %d, used_model=%s)",
        len(plan),
        state.iteration,
        result.used_model,
    )

    # Émission event si bus dispo
    if deps.event_bus is not None:
        from jarvis.orchestrator.events import PlanProducedEvent
        await deps.event_bus.emit(
            PlanProducedEvent(
                session_id=state.session_id,
                iteration=state.iteration,
                steps=[
                    {
                        "id": s.id,
                        "tool": s.tool,
                        "rationale": s.rationale[:200],
                    }
                    for s in plan
                ],
            )
        )

    return {
        "plan": plan,
        "current_step": 0,
        # On reset les action_results et verification au début d'un replan,
        # MAIS via add reducer ils s'accumuleraient. On laisse le graph
        # s'en occuper via une étape "reset" si replan. Pour le MVP, on
        # garde l'historique cumulé — utile pour le critic.
    }


def _error(node: str, exc: Exception, message: str, **context) -> dict[str, Any]:
    """Helper pour produire un patch d'erreur."""
    return {
        "errors": [
            ErrorRecord(
                node=node,
                type=type(exc).__name__,
                message=f"{message}: {exc}",
                context=context,
            )
        ]
    }


def _extract_json_payload(raw: str) -> str:
    """Nettoie une réponse LLM pour en extraire le JSON.

    Gère :
    - Les blocs ``<think>...</think>`` (Qwen3, DeepSeek-R1, etc.) qui
      précèdent souvent la réponse réelle.
    - Les fences markdown ``json ... `` ou ` ... `.
    - Le texte parasite avant le premier ``{`` ou après le dernier ``}``.

    Si rien ne ressemble à du JSON, retourne ``raw`` tel quel et c'est
    ``json.loads`` qui plantera proprement (et sera capturé par le caller).
    """
    s = raw

    # 1. Strip <think>...</think> (peut être multi-ligne)
    import re
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()

    # 2. Strip fences markdown
    if s.startswith("```"):
        # Format ```json\n...\n``` ou ```\n...\n```
        lines = s.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    # 3. Découpe sur les accolades extrêmes — utile si le LLM ajoute du
    # texte d'introduction comme "Voici le plan :\n{...}"
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last != -1 and last > first:
        s = s[first : last + 1]

    return s