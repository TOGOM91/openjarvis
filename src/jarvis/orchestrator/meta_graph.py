"""Meta-graph : dispatcher → sub-agent → finalize.

Architecture :

    START → dispatch → invoke_sub_agent → finalize → END

Le ``dispatch`` choisit un sub-agent. ``invoke_sub_agent`` construit le
graphe du sub-agent choisi et l'invoque avec le state initial. Le state
final du sub-agent EST le state final du meta-graph (les champs sont
identiques — ``AgentState``).

Conception : on n'utilise PAS LangGraph pour ce méta-niveau au MVP. Une
fonction async simple suffit — 3 étapes séquentielles, pas de branche
complexe. Si on veut plus de logique (ré-essai avec un autre agent,
chaining…), on passera à un vrai StateGraph.

C'est rétro-compatible : si on construit le meta_graph avec un registry
qui ne contient que ``default``, le dispatcher choisit instantanément
``default`` (sans appel LLM) et le comportement est strictement
équivalent à appeler ``build_graph(deps)`` directement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from jarvis.orchestrator.agents.registry import AgentRegistry
from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.dispatcher import DispatchResult, dispatch
from jarvis.orchestrator.events import DoneEvent
from jarvis.orchestrator.state import AgentState

logger = logging.getLogger(__name__)


@dataclass
class MetaGraph:
    """Encapsule la logique meta : dispatch + invocation sub-agent.

    Pourquoi une classe et pas une fonction ? Pour pouvoir tenir
    ``agent_registry`` + ``deps`` sans les passer à chaque appel, et
    pouvoir exposer une interface ``ainvoke()`` similaire à un
    ``CompiledGraph``.
    """

    agent_registry: AgentRegistry
    deps: Deps

    async def ainvoke(self, initial_state: AgentState) -> dict[str, Any]:
        """Reproduit la signature ``CompiledGraph.ainvoke``.

        Retourne le state final sous forme de dict (compatible avec ce
        que produit LangGraph).
        """
        # 1. Dispatch
        dispatch_result = await dispatch(
            intent=initial_state.intent,
            agent_registry=self.agent_registry,
            router=self.deps.router,
        )
        logger.info(
            "MetaGraph : agent='%s' (fallback=%s) — %s",
            dispatch_result.agent_name,
            dispatch_result.fallback_used,
            dispatch_result.reasoning[:120],
        )

        # 2. Construit le sub-agent et l'invoque
        sub_agent = self.agent_registry.get(dispatch_result.agent_name)
        sub_graph = sub_agent.build_graph(self.deps)
        final_state = await sub_graph.ainvoke(initial_state)

        # 3. Annote le state final avec le choix du dispatcher
        # On enrichit le final_answer si présent pour tracer le routing
        # (utile en debug ; le dispatcher_meta est aussi exposé séparément).
        if isinstance(final_state, dict):
            final_state.setdefault("dispatcher_meta", {
                "agent": dispatch_result.agent_name,
                "reasoning": dispatch_result.reasoning,
                "fallback_used": dispatch_result.fallback_used,
            })

        return final_state


def build_meta_graph(
    deps: Deps, agent_registry: AgentRegistry
) -> MetaGraph:
    """Factory pour symétrie avec ``build_graph(deps)``."""
    return MetaGraph(agent_registry=agent_registry, deps=deps)
