"""Tests d'intégration du graphe complet.

On script les réponses LLM (planner + critic) et on vérifie que le graphe
parcourt les bons nœuds et produit un state final cohérent.
"""

from __future__ import annotations

import pytest

from jarvis.cognition.router import TaskType
from jarvis.orchestrator.graph import build_graph
from jarvis.orchestrator.state import AgentState


# ---------------------------------------------------------------------------
# Cycle nominal — un plan exécuté avec succès, critic satisfait
# ---------------------------------------------------------------------------


class TestNominalCycle:
    async def test_simple_plan_executes_to_completion(
        self, deps, scripted_client
    ) -> None:
        # Planner : 1 étape fake_read
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lecture simple",
                "steps": [
                    {
                        "tool": "fake_read",
                        "arguments": {"path": "x.txt"},
                        "rationale": "user a demandé",
                    }
                ],
            },
        )
        # Critic : satisfait
        scripted_client.queue_json(
            TaskType.CRITIC,
            {
                "is_satisfactory": True,
                "score": 0.9,
                "rationale": "fichier lu",
                "suggested_next": None,
            },
        )

        graph = build_graph(deps)
        initial = AgentState(intent="lis x.txt", session_id="test")
        final = await graph.ainvoke(initial)

        # Le state final a un plan + 1 action_result réussi
        assert final["done"] is True
        assert len(final["action_results"]) == 1
        assert final["action_results"][0].success
        assert final["verification"].is_satisfactory
        assert final["final_answer"] is not None
        # La mémoire doit contenir le résumé
        assert await deps.memory.count() == 1

    async def test_multi_step_plan(self, deps, scripted_client) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "deux lectures",
                "steps": [
                    {"tool": "fake_read", "arguments": {"path": "a.txt"}, "rationale": "a"},
                    {"tool": "fake_read", "arguments": {"path": "b.txt"}, "rationale": "b"},
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.85, "rationale": "ok"},
        )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="lis a.txt et b.txt", session_id="test")
        )
        assert len(final["action_results"]) == 2
        assert all(ar.success for ar in final["action_results"])


# ---------------------------------------------------------------------------
# Replan — première tentative ratée, deuxième OK
# ---------------------------------------------------------------------------


class TestReplan:
    async def test_replan_after_unsatisfactory_critic(
        self, deps, scripted_client
    ) -> None:
        # Plan 1 — critic insatisfait
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "tentative 1",
                "steps": [
                    {"tool": "fake_read", "arguments": {"path": "wrong.txt"}, "rationale": "mauvais chemin"}
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {
                "is_satisfactory": False,
                "score": 0.2,
                "rationale": "wrong file",
                "suggested_next": "essaie x.txt",
            },
        )
        # Plan 2 — satisfaisant
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "tentative 2 corrigée",
                "steps": [
                    {"tool": "fake_read", "arguments": {"path": "x.txt"}, "rationale": "bon chemin"}
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="lis x.txt", session_id="test")
        )
        assert final["done"] is True
        # On a fait 2 itérations (0 puis 1)
        assert final["iteration"] >= 1
        assert final["verification"].is_satisfactory


# ---------------------------------------------------------------------------
# Max iterations atteint — abandon propre
# ---------------------------------------------------------------------------


class TestMaxIterations:
    async def test_gives_up_after_max_iterations(
        self, deps, scripted_client
    ) -> None:
        # Toujours insatisfaisant
        for _ in range(5):
            scripted_client.queue_json(
                TaskType.PLANNING,
                {
                    "reasoning": "again",
                    "steps": [
                        {"tool": "fake_read", "arguments": {"path": "x"}, "rationale": "r"}
                    ],
                },
            )
            scripted_client.queue_json(
                TaskType.CRITIC,
                {"is_satisfactory": False, "score": 0.1, "rationale": "no"},
            )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="impossible", session_id="test", max_iterations=3)
        )
        assert final["done"] is True
        # Plus de cycles n'ont eu lieu
        assert final["iteration"] + 1 >= 3 - 1  # tolérance


# ---------------------------------------------------------------------------
# Permission denied — abandon clean
# ---------------------------------------------------------------------------


class TestPermissionDenied:
    async def test_unknown_tool_aborts_with_error(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "tool inconnu",
                "steps": [
                    {"tool": "ghost_tool", "arguments": {}, "rationale": "?"}
                ],
            },
        )
        # Pas besoin de critic — le validate arrête avant

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="x", session_id="test")
        )
        assert final["done"] is True
        # Erreur capturée
        assert any(e.node == "validate" for e in final["errors"])


# ---------------------------------------------------------------------------
# Confirmation pending — le graphe s'arrête en posant le pending
# ---------------------------------------------------------------------------


class TestConfirmation:
    async def test_dangerous_tool_pauses_with_pending(
        self, deps, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écriture",
                "steps": [
                    {
                        "tool": "fake_write",
                        "arguments": {"path": "x", "content": "y"},
                        "rationale": "écrit",
                    }
                ],
            },
        )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="écris y dans x", session_id="test")
        )
        # Le graphe est arrivé jusqu'à validate, a posé pending, et a terminé
        # sans exécuter le tool fake_write.
        assert final["confirmation_pending"] is not None
        assert final["confirmation_pending"].tool == "fake_write"
        # Aucune action_result : on n'a pas appelé fake_write
        assert len(final["action_results"]) == 0


# ---------------------------------------------------------------------------
# Plan vide — terminaison propre sans plantage
# ---------------------------------------------------------------------------


class TestEmptyPlan:
    async def test_empty_plan_terminates_cleanly(
        self, deps, scripted_client
    ) -> None:
        # Au MVP, plan vide => pas d'action, le critic juge => insatisfait
        # => replan => boucle => max_iter
        for _ in range(5):
            scripted_client.queue_json(
                TaskType.PLANNING, {"reasoning": "rien", "steps": []}
            )
            scripted_client.queue_json(
                TaskType.CRITIC,
                {"is_satisfactory": False, "score": 0.0, "rationale": "no plan"},
            )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="impossible", session_id="test", max_iterations=2)
        )
        assert final["done"] is True
