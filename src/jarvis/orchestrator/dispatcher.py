"""Dispatcher : un LLM choisit le sub-agent le mieux adapté à l'intent.

Conventions :
- Un seul appel LLM par cycle (pas de retry — fallback transparent sur
  ``default`` en cas de problème).
- Sortie JSON forcée : ``{"agent": "<nom>", "reasoning": "..."}``.
- Le LLM reçoit la liste des agents disponibles via leur ``AgentSpec``.
- Si le LLM choisit un agent inconnu ou si le JSON est invalide → fallback
  sur ``default``. Le système doit toujours produire une réponse.

Le dispatcher est *facultatif* : la gateway peut décider de bypass et
appeler directement le ``DefaultAgent`` (mode "single-agent legacy").
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from jarvis.adapters.llm.base import GenerationOptions, Message
from jarvis.cognition.router import TaskType
from jarvis.orchestrator.agents.registry import AgentRegistry

logger = logging.getLogger(__name__)


DISPATCHER_SYSTEM = """\
Tu es le dispatcher d'un assistant personnel multi-agents. Ton rôle :
analyser l'intention de l'utilisateur et choisir UN seul sub-agent dans
la liste fournie qui sera le mieux placé pour la traiter.

Règles strictes :
1. Tu réponds UNIQUEMENT en JSON valide, sans texte autour.
2. Tu choisis dans la liste ``agents`` (champ ``name``). Tu n'inventes pas
   de nom.
3. Si l'intention couvre plusieurs domaines ou si aucun agent spécialisé
   ne convient clairement, tu choisis ``default`` (qui est généraliste).
4. Tu privilégies la précision : ne choisis un agent spécialisé que si tu
   es sûr qu'il est plus pertinent que ``default``.

Format de sortie :
{
  "agent": "<nom-exact-d-un-agent>",
  "reasoning": "Une phrase courte expliquant le choix."
}
"""


@dataclass(frozen=True)
class DispatchResult:
    """Résultat du dispatcher."""

    agent_name: str
    reasoning: str
    fallback_used: bool  # True si on a dû tomber sur 'default' faute d'avoir mieux


def _build_user_prompt(intent: str, registry: AgentRegistry) -> str:
    specs_json = json.dumps(
        registry.list_specs(), ensure_ascii=False, indent=2
    )
    return (
        "## Intention utilisateur\n"
        f"{intent}\n\n"
        "## Agents disponibles\n"
        "```json\n"
        f"{specs_json}\n"
        "```\n\n"
        "Choisis l'agent le plus pertinent. Si rien ne convient parfaitement, "
        "réponds avec ``default``."
    )


async def dispatch(
    intent: str,
    agent_registry: AgentRegistry,
    router,
) -> DispatchResult:
    """Décide quel sub-agent invoquer pour cet intent.

    Args:
        intent: l'intention utilisateur en langage naturel.
        agent_registry: registre des sub-agents disponibles.
        router: ``ModelRouter`` pour appeler le LLM.

    Returns:
        Un ``DispatchResult``. ``fallback_used=True`` indique que la décision
        provient du fallback (erreur LLM, JSON invalide, agent inconnu, etc.)
        plutôt qu'une vraie décision.

    Garanties :
    - Retourne toujours un ``agent_name`` qui existe dans le registry.
    - Ne lève jamais d'exception : tout échec est rattrapé en fallback.
    """
    default_name = agent_registry.DEFAULT_AGENT_NAME

    # Si un seul agent (default), pas besoin de demander au LLM
    if len(agent_registry) <= 1:
        return DispatchResult(
            agent_name=default_name,
            reasoning="Aucun sub-agent spécialisé enregistré.",
            fallback_used=False,
        )

    try:
        result = await router.invoke(
            TaskType.PLANNING,
            [
                Message.system(DISPATCHER_SYSTEM),
                Message.user(_build_user_prompt(intent, agent_registry)),
            ],
            options=GenerationOptions(response_format="json", temperature=0.0),
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("dispatcher LLM call failed")
        return DispatchResult(
            agent_name=default_name,
            reasoning=f"Erreur LLM dispatcher : {e}",
            fallback_used=True,
        )

    raw = result.response.content.strip()
    from jarvis.orchestrator.nodes.plan import _extract_json_payload
    raw = _extract_json_payload(raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("dispatcher : JSON invalide → fallback default")
        return DispatchResult(
            agent_name=default_name,
            reasoning="JSON invalide produit par le dispatcher.",
            fallback_used=True,
        )

    if not isinstance(parsed, dict):
        return DispatchResult(
            agent_name=default_name,
            reasoning="Sortie dispatcher n'est pas un objet.",
            fallback_used=True,
        )

    chosen = str(parsed.get("agent") or "").strip()
    reasoning = str(parsed.get("reasoning") or "")[:300]

    if not chosen or not agent_registry.has(chosen):
        logger.info(
            "dispatcher : agent '%s' inconnu → fallback default", chosen
        )
        return DispatchResult(
            agent_name=default_name,
            reasoning=f"Agent demandé '{chosen}' inconnu, fallback default.",
            fallback_used=True,
        )

    logger.info("dispatcher : agent choisi = %s", chosen)
    return DispatchResult(
        agent_name=chosen,
        reasoning=reasoning,
        fallback_used=False,
    )
