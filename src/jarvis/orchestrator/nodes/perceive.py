"""Nœud perceive — assemble le contexte de la session.

Rôle : récupérer les informations dont le planner aura besoin avant de
décomposer l'intention. Au MVP, deux sources :

1. Un RAG basique sur la mémoire avec l'intent comme query.
2. (Plus tard) capture écran + OCR, lecture filesystem, etc.

Le nœud échoue *silencieusement* en cas de problème de mémoire — la
perception n'est pas critique pour produire un plan. On note l'erreur dans
``errors`` pour debug, mais on n'interrompt pas le cycle.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.capabilities.memory.base import MemoryQuery
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.state import AgentState, ErrorRecord, Observation

logger = logging.getLogger(__name__)


async def perceive_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Charge le contexte mémoire pertinent pour l'intent."""
    if deps.memory is None:
        # Pas de mémoire configurée → on saute silencieusement
        return {}

    try:
        hits = await deps.memory.search(
            MemoryQuery(text=state.intent, limit=5, session_id=state.session_id)
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("perceive_node : recall mémoire échoué")
        return {
            "errors": [
                ErrorRecord(
                    node="perceive",
                    type=type(e).__name__,
                    message=str(e),
                )
            ]
        }

    memory_context = [
        {
            "id": h.record.id,
            "content": h.record.content,
            "score": h.score,
            "tags": h.record.tags,
            "importance": h.record.importance,
        }
        for h in hits
    ]

    observation = Observation(
        kind="memory",
        content=f"Mémoire : {len(memory_context)} éléments pertinents récupérés.",
        meta={"count": len(memory_context)},
    )

    return {
        "memory_context": memory_context,
        "observations": [observation],
    }
