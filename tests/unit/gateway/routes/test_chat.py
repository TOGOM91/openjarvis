"""Tests d'intégration HTTP des routes /chat et /chat/confirm."""

from __future__ import annotations

import pytest

from jarvis.cognition.router import TaskType


class TestChatNominal:
    async def test_simple_completed(self, client, scripted_client) -> None:
        # Planner : 1 étape
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lister",
                "steps": [
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"}
                ],
            },
        )
        # Critic : satisfait
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        resp = await client.post("/chat", json={"intent": "liste"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert data["session_id"].startswith("sess_")
        assert len(data["actions"]) == 1
        assert data["actions"][0]["tool"] == "fake_list"
        assert data["actions"][0]["success"]
        assert data["final_answer"]

    async def test_session_id_reused(self, client, scripted_client) -> None:
        # Premier appel
        scripted_client.queue_json(
            TaskType.PLANNING,
            {"reasoning": "x", "steps": []},
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )
        resp1 = await client.post(
            "/chat", json={"intent": "test", "session_id": "my-sess"}
        )
        assert resp1.status_code == 200
        assert resp1.json()["session_id"] == "my-sess"

    async def test_empty_intent_rejected(self, client) -> None:
        resp = await client.post("/chat", json={"intent": ""})
        assert resp.status_code == 422  # Pydantic validation


class TestConfirmation:
    async def test_dangerous_tool_returns_confirmation_required(
        self, client, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {
                        "tool": "fake_save",
                        "arguments": {"path": "x.txt", "content": "y"},
                        "rationale": "save",
                    }
                ],
            },
        )

        resp = await client.post("/chat", json={"intent": "écris y dans x"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "confirmation_required"
        assert data["resume_token"]
        assert data["confirmation"]["tool"] == "fake_save"
        assert "fs.write" in data["confirmation"]["required_scopes"]
        # Aucune action n'a été exécutée
        assert data["actions"] == []

    async def test_confirm_accepted_executes(
        self, client, scripted_client
    ) -> None:
        # Phase 1 : planner + pause sur confirmation
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {
                        "tool": "fake_save",
                        "arguments": {"path": "x.txt", "content": "y"},
                        "rationale": "save",
                    }
                ],
            },
        )
        # Phase 2 (après confirmation) : critic est appelé après act
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        resp1 = await client.post("/chat", json={"intent": "écris"})
        token = resp1.json()["resume_token"]

        resp2 = await client.post(
            "/chat/confirm",
            json={"resume_token": token, "decision": "accepted"},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["status"] == "completed"
        assert len(data2["actions"]) == 1
        assert data2["actions"][0]["success"]

    async def test_confirm_rejected_aborts_cleanly(
        self, client, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {
                        "tool": "fake_save",
                        "arguments": {"path": "x.txt", "content": "y"},
                        "rationale": "r",
                    }
                ],
            },
        )

        resp1 = await client.post("/chat", json={"intent": "écris"})
        token = resp1.json()["resume_token"]

        resp2 = await client.post(
            "/chat/confirm",
            json={"resume_token": token, "decision": "rejected"},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        # On a une réponse finale qui mentionne le refus
        assert "refusée" in (data2["final_answer"] or "").lower()
        # Aucune action exécutée
        assert data2["actions"] == []

    async def test_unknown_resume_token_410(self, client) -> None:
        resp = await client.post(
            "/chat/confirm",
            json={"resume_token": "rt_ghost", "decision": "accepted"},
        )
        assert resp.status_code == 410  # Gone : token inconnu/expiré

    async def test_resume_token_one_shot(self, client, scripted_client) -> None:
        """Un token ne peut être utilisé qu'une fois."""
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {"tool": "fake_save", "arguments": {"path": "x", "content": "y"}, "rationale": "r"}
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC, {"is_satisfactory": True, "score": 0.9, "rationale": "ok"}
        )

        resp1 = await client.post("/chat", json={"intent": "écris"})
        token = resp1.json()["resume_token"]

        # 1ère utilisation OK
        resp2 = await client.post(
            "/chat/confirm",
            json={"resume_token": token, "decision": "accepted"},
        )
        assert resp2.status_code == 200

        # 2e utilisation : 410
        resp3 = await client.post(
            "/chat/confirm",
            json={"resume_token": token, "decision": "accepted"},
        )
        assert resp3.status_code == 410


class TestErrors:
    async def test_invalid_payload_rejected(self, client) -> None:
        resp = await client.post("/chat", json={"bogus": 1})
        assert resp.status_code == 422
