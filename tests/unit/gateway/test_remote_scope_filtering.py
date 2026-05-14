"""Tests d'intégration : filtrage des scopes blocked-remote au niveau du graphe.

Scénario clé de l'étape 11 :
- Une requête remote (IP non-loopback) appelle un agent qui veut écrire
  un fichier (scope fs.write, listé dans remote_blocked_scopes).
- Le graphe doit refuser au niveau validate_node, sans même demander
  confirmation, et terminer avec une erreur explicite.

À l'inverse, en local, le même scénario aboutit à une confirmation
classique (le scope est dangereux mais non bloqué en local).
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from jarvis.cognition.router import TaskType
from jarvis.gateway.app import create_app


@pytest.fixture
def sync_local(mock_app_state):
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


@pytest.fixture
def sync_remote(mock_app_state):
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("192.168.1.50", 50000)) as c:
        yield c


def _queue_save_plan(scripted_client) -> None:
    """Plan qui appelle fake_save (scope fs.write)."""
    scripted_client.queue_json(
        TaskType.PLANNING,
        {
            "reasoning": "écriture demandée",
            "steps": [
                {
                    "tool": "fake_save",
                    "arguments": {"path": "x.txt", "content": "y"},
                    "rationale": "ecrire",
                }
            ],
        },
    )


class TestLocalAllowsWithConfirmation:
    def test_local_save_returns_confirmation_required(
        self, sync_local, scripted_client
    ) -> None:
        _queue_save_plan(scripted_client)
        r = sync_local.post("/chat", json={"intent": "écris"})
        assert r.status_code == 200
        data = r.json()
        # En local, fs.write est dangereux → confirmation, pas refus
        assert data["status"] == "confirmation_required"
        assert data["resume_token"]


class TestRemoteBlocksOutright:
    def test_remote_save_is_denied(
        self, sync_remote, scripted_client, mock_app_state
    ) -> None:
        # Token requis pour passer le middleware remote
        issued = mock_app_state.token_store.create(label="remote")
        _queue_save_plan(scripted_client)

        r = sync_remote.post(
            "/chat",
            headers={"Authorization": f"Bearer {issued.secret}"},
            json={"intent": "écris"},
        )
        assert r.status_code == 200
        data = r.json()
        # Le graphe doit avoir abandonné au validate (pas de confirmation)
        assert data["status"] in ("failed", "completed")  # selon final_answer
        assert data["resume_token"] is None
        # Le message final indique le scope manquant ou interdit remote
        final = (data.get("final_answer") or "").lower()
        errors = " ".join(data.get("errors", [])).lower()
        combined = final + " " + errors
        assert (
            "remote" in combined or "fs.write" in combined or "scope" in combined
        ), f"Erreur attendue, reçu : final={final!r}, errors={errors!r}"
        # Aucune action n'a été exécutée (pas de fake_save effectif)
        assert data["actions"] == []


class TestReadStillWorksRemote:
    def test_remote_read_allowed(
        self, sync_remote, scripted_client, mock_app_state
    ) -> None:
        """fs.read n'est pas dans remote_blocked_scopes — doit fonctionner."""
        issued = mock_app_state.token_store.create()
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
        r = sync_remote.post(
            "/chat",
            headers={"Authorization": f"Bearer {issued.secret}"},
            json={"intent": "liste"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "completed"
        assert len(data["actions"]) == 1
