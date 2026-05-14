"""Test end-to-end du streaming : serveur uvicorn réel + client WS.

On démarre la gateway dans une coroutine uvicorn sur un port aléatoire,
puis on connecte le JarvisClient via stream_chat() et on vérifie qu'on
reçoit la séquence d'events attendue.

C'est plus lent que les tests unitaires mais ça valide la chaîne complète :
client websockets → uvicorn → FastAPI WS route → bus → événements graphe.
"""

from __future__ import annotations

import asyncio
import socket

import pytest

from jarvis.cognition.router import TaskType
from jarvis.gateway.app import create_app
from jarvis.gui.client import JarvisClient


def _free_port() -> int:
    """Trouve un port libre sur localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def running_server(mock_app_state):
    """Démarre uvicorn sur un port libre, le shut down après le test."""
    import uvicorn

    app = create_app(app_state=mock_app_state)
    port = _free_port()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())

    # Attendre que le serveur soit prêt
    for _ in range(50):
        if server.started:
            break
        await asyncio.sleep(0.05)
    else:
        task.cancel()
        pytest.fail("uvicorn n'a pas démarré à temps")

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


class TestE2EStream:
    async def test_full_cycle_streams_events(
        self, running_server, scripted_client
    ) -> None:
        # Script LLM : plan + critic OK
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "lecture",
                "steps": [
                    {"tool": "fake_list", "arguments": {"path": ""}, "rationale": "r"}
                ],
            },
        )
        scripted_client.queue_json(
            TaskType.CRITIC,
            {"is_satisfactory": True, "score": 0.9, "rationale": "ok"},
        )

        client = JarvisClient(base_url=running_server)
        try:
            events = []
            async for ev in client.stream_chat("liste"):
                events.append(ev)
        finally:
            await client.aclose()

        # Au minimum cycle_started, plan_produced, step_started, step_completed, verification, done
        types = [e["type"] for e in events]
        assert types[0] == "cycle_started"
        assert types[-1] == "done"
        assert "plan_produced" in types
        assert "step_started" in types
        assert "step_completed" in types
        assert "verification" in types

        # L'event done final porte le status complet
        done = events[-1]
        assert done["status"] == "completed"

    async def test_confirmation_required_in_stream(
        self, running_server, scripted_client
    ) -> None:
        scripted_client.queue_json(
            TaskType.PLANNING,
            {
                "reasoning": "écrire",
                "steps": [
                    {"tool": "fake_save", "arguments": {"path": "x", "content": "y"}, "rationale": "r"}
                ],
            },
        )

        client = JarvisClient(base_url=running_server)
        try:
            events = []
            async for ev in client.stream_chat("écris"):
                events.append(ev)
        finally:
            await client.aclose()

        types = [e["type"] for e in events]
        assert "confirmation_required" in types
        # done final avec status confirmation_required + resume_token
        done = events[-1]
        assert done["type"] == "done"
        assert done["status"] == "confirmation_required"
        assert done["resume_token"] is not None
