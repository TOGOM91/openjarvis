"""Construction du graphe LangGraph de l'agent.

Topologie :

    START → perceive → plan → validate → [act | confirm_wait | end]
                                            ↓
                                          verify
                                            ↓
                              [next_step | remember | replan]
                                            ↓
                                       remember → END

Détail des transitions conditionnelles :

- **validate** :
    - si ``confirmation_pending`` est posé → on s'arrête là (interrupt-like).
      Au MVP, on retourne simplement avec ``done=False`` et l'orchestrateur
      externe (gateway) gère la pause. *Note* : LangGraph 1.x propose des
      ``interrupt()`` natifs, on en restera à un schéma simple au MVP.
    - si ``done=True`` (refusé / permission denied) → END.
    - sinon → act.

- **act** :
    - si ``current_step >= len(plan)`` après l'exécution → verify.
    - sinon (étapes restantes) → validate (boucle interne sur les étapes).

- **verify** :
    - si ``verification.is_satisfactory`` → remember → END.
    - sinon si ``iteration < max_iterations`` → on incrémente iteration et
      on retourne à plan (replan).
    - sinon → END avec un état "max iterations atteint".

L'objet retourné par ``build_graph`` est un ``CompiledGraph`` LangGraph
qu'on peut invoquer via ``await graph.ainvoke(state)``.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from jarvis.orchestrator.deps import Deps
from jarvis.orchestrator.nodes import (
    act_node,
    perceive_node,
    plan_node,
    remember_node,
    validate_node,
    verify_node,
)
from jarvis.orchestrator.state import AgentState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Edges conditionnels
# ---------------------------------------------------------------------------


def _from_validate(
    state: AgentState,
) -> Literal["act", "confirmation_pause", "end"]:
    """Décision après validate."""
    if state.done:
        return "end"
    if state.confirmation_pending is not None:
        # On s'arrête : l'orchestrateur externe gérera la pause.
        return "confirmation_pause"
    return "act"


def _from_act(state: AgentState) -> Literal["validate", "verify"]:
    """Après act : étape suivante ou verify si plan terminé."""
    if state.plan and state.current_step < len(state.plan):
        return "validate"
    return "verify"


def _from_verify(state: AgentState) -> Literal["remember", "replan", "end"]:
    """Après verify : satisfait → remember, sinon replan ou abandon."""
    v = state.verification
    if v is not None and v.is_satisfactory:
        return "remember"
    if state.iteration + 1 < state.max_iterations:
        return "replan"
    return "end"


# ---------------------------------------------------------------------------
# Nœud "replan reset"
# ---------------------------------------------------------------------------


async def replan_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Pseudo-nœud qui prépare un replan : incrémente iteration, reset le
    plan et current_step. Les action_results restent pour que le critic
    voie ce qui a déjà été tenté."""
    return {
        "iteration": state.iteration + 1,
        "plan": None,
        "current_step": 0,
        # On reset confirmation pour ce replan
        "confirmation_pending": None,
        "confirmation_decision": None,
    }


# ---------------------------------------------------------------------------
# Pseudo-nœud final answer
# ---------------------------------------------------------------------------


async def finalize_node(state: AgentState, deps: Deps) -> dict[str, Any]:
    """Produit la réponse finale en synthétisant les résultats.

    Logique :
    1. Si ``final_answer`` est déjà posé (ex: par validate en cas de refus,
       ou en mode "plan vide → pas d'erreur, l'agent a estimé qu'il n'y avait
       rien à faire"), on le respecte.
    2. Si la dernière action réussie est un tool ``answer``, on utilise son
       texte directement comme réponse — c'est le cas conversationnel pur
       (l'agent répond, point).
    3. Sinon, on synthétise un résumé des actions exécutées.
    """
    if state.final_answer:
        # Déjà posé (ex: par validate en cas de refus)
        return {"done": True}

    if not state.action_results:
        return {
            "final_answer": "Aucune action n'a pu être exécutée.",
            "done": True,
        }

    success_results = [ar for ar in state.action_results if ar.success]
    if not success_results:
        errors = "; ".join(
            f"{ar.tool}: {ar.error or 'échec'}" for ar in state.action_results
        )
        return {
            "final_answer": f"Toutes les actions ont échoué : {errors}",
            "done": True,
        }

    # Cas conversationnel : si une action ``answer`` a réussi, son contenu
    # EST la réponse finale. On la prend (la dernière en date — l'agent
    # peut avoir résumé après avoir agi).
    answer_actions = [ar for ar in success_results if ar.tool == "answer"]
    if answer_actions:
        return {
            "final_answer": answer_actions[-1].summary,
            "done": True,
        }

    # Sinon, synthèse classique
    lines = [f"• {ar.tool} : {ar.summary}" for ar in success_results]
    summary = "\n".join(lines)
    return {
        "final_answer": (
            f"Tâche accomplie ({len(success_results)}/{len(state.action_results)} actions OK).\n\n"
            f"{summary}"
        ),
        "done": True,
    }


# ---------------------------------------------------------------------------
# Construction du graphe
# ---------------------------------------------------------------------------


def build_graph(deps: Deps) -> Any:
    """Construit et compile le graphe LangGraph.

    L'objet retourné est invocable via ``await graph.ainvoke(initial_state)``
    où ``initial_state`` est un dict conforme à ``AgentState``.

    L'injection des deps se fait via une closure : chaque nœud du graphe
    appelle la fonction réelle avec ``deps`` capturé. C'est plus propre que
    de polluer le state avec les deps.
    """
    sg = StateGraph(AgentState)

    # On wrappe chaque nœud pour injecter deps
    def _wrap(fn):
        async def wrapped(state: AgentState) -> dict[str, Any]:
            return await fn(state, deps)
        return wrapped

    sg.add_node("perceive", _wrap(perceive_node))
    sg.add_node("plan", _wrap(plan_node))
    sg.add_node("validate", _wrap(validate_node))
    sg.add_node("act", _wrap(act_node))
    sg.add_node("verify", _wrap(verify_node))
    sg.add_node("replan", _wrap(replan_node))
    sg.add_node("remember", _wrap(remember_node))
    sg.add_node("finalize", _wrap(finalize_node))

    # Edges
    sg.add_edge(START, "perceive")
    sg.add_edge("perceive", "plan")
    sg.add_edge("plan", "validate")

    sg.add_conditional_edges(
        "validate",
        _from_validate,
        {
            "act": "act",
            "confirmation_pause": "finalize",  # on termine en posant le pending
            "end": "finalize",
        },
    )

    sg.add_conditional_edges(
        "act",
        _from_act,
        {
            "validate": "validate",
            "verify": "verify",
        },
    )

    sg.add_conditional_edges(
        "verify",
        _from_verify,
        {
            "remember": "remember",
            "replan": "replan",
            "end": "finalize",
        },
    )

    sg.add_edge("replan", "plan")
    sg.add_edge("remember", "finalize")
    sg.add_edge("finalize", END)

    return sg.compile()
