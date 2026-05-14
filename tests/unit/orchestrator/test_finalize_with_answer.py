"""Test d'intégration : si une action ``answer`` réussit, son texte
devient le ``final_answer`` sans synthèse parasite."""

from __future__ import annotations

import pytest

from jarvis.capabilities.tools.conversation import answer as answer_tool
from jarvis.cognition.router import TaskType
from jarvis.orchestrator.graph import build_graph
from jarvis.orchestrator.state import AgentState


class TestAnswerBecomesFinalAnswer:
    async def test_simple_greeting(self, deps, scripted_client) -> None:
        # On ajoute answer au registry (conftest n'en a pas par défaut)
        deps.registry.register(answer_tool)

        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "salutation",
                "steps": [
                    {
                        "tool": "answer",
                        "arguments": {"text": "Bonjour ! Je suis Jarvis."},
                        "rationale": "réponse directe",
                    }
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="Bonjour", session_id="test")
        )
        assert final["final_answer"] == "Bonjour ! Je suis Jarvis."
        assert final["status"] if "status" in final else True  # tolérant

    async def test_answer_after_actions(self, deps, scripted_client) -> None:
        """Plan : lecture + answer de synthèse. final_answer = texte de answer."""
        deps.registry.register(answer_tool)

        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lecture puis synthèse",
                "steps": [
                    {"tool": "fake_read", "arguments": {"path": "x"}, "rationale": "lire"},
                    {"tool": "answer", "arguments": {"text": "Le fichier contient X."}, "rationale": "synthèse"},
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        graph = build_graph(deps)
        final = await graph.ainvoke(
            AgentState(intent="lis x", session_id="test")
        )
        assert final["final_answer"] == "Le fichier contient X."
