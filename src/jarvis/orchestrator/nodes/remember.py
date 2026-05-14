"""Nœud remember — persiste les conclusions du cycle.

Rôle : à la fin d'un cycle réussi, on écrit en mémoire un *résumé* de
ce qui s'est passé. C'est ce qui rend l'agent capable d'apprendre au fil
des sessions :
- les préférences user énoncées,
- les résultats clés des tâches accomplies,
- les erreurs récurrentes à éviter.

Important : on ne stocke PAS tout l'historique d'actions (qui vit dans
l'audit log JSONL). On stocke un *résumé sémantique* exploitable au RAG
ultérieur.

Au MVP : on écrit simplement l'intent + un summary court des résultats.
À terme : un LLM "résumeur" dédié produira le résumé sémantique optimal.
"""

from __future__ import annotations

import logging
from typing import Any

from jarvis.capabilities.memory.base import MemoryRecord
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.state import AgentState, ErrorRecord

logger = logging.getLogger(__name__)


async def remember_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Écrit un résumé du cycle en mémoire si réussi et mémoire disponible."""
    if deps.memory is None:
        return {}

    # On ne mémorise que les cycles satisfaisants (sinon on encombre la
    # mémoire avec des échecs — qui sont déjà tracés dans l'audit).
    if state.verification is None or not state.verification.is_satisfactory:
        return {}

    success_count = sum(1 for ar in state.action_results if ar.success)
    summary = (
        f"Intent : {state.intent}\n"
        f"Résolu en {len(state.action_results)} action(s) "
        f"({success_count} OK). "
        f"Score critic : {state.verification.score:.2f}."
    )

    # Importance dérivée du score : un cycle excellent (>0.9) mérite une
    # importance haute. Un cycle juste satisfaisant en bas (~0.6) reste
    # modeste.
    importance = max(0.4, min(0.9, state.verification.score))

    record = MemoryRecord(
        content=summary,
        tags=["task_outcome"],
        session_id=state.session_id,
        importance=importance,
        data={
            "intent": state.intent,
            "actions": [
                {"tool": ar.tool, "success": ar.success}
                for ar in state.action_results
            ],
            "score": state.verification.score,
        },
    )

    try:
        await deps.memory.write(record)
        logger.info(
            "remember_node : record écrit (importance=%.2f)", importance
        )
    except Exception as e:  # noqa: BLE001
        return {
            "errors": [
                ErrorRecord(
                    node="remember",
                    type=type(e).__name__,
                    message=f"memory write failed: {e}",
                )
            ]
        }

    return {}
