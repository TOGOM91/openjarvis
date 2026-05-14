"""Tests d'intégration du middleware d'authentification.

On utilise TestClient et on simule différents scenarios :
- Local sans auth requise → passe
- Local avec auth requise → 401 sans token
- Avec token valide → 200
- Avec token invalide → 401
- Avec token révoqué → 401
- Routes exemptes (/health) → toujours OK
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from jarvis.gateway.app import create_app


# ---------------------------------------------------------------------------
# Fixtures spécifiques (mock_app_state vient de conftest gateway)
# ---------------------------------------------------------------------------


@pytest.fixture
def sync_client(mock_app_state):
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


@pytest.fixture
def sync_client_local_auth(mock_app_state):
    """Variant : require_local_auth = True (auth obligatoire même en local)."""
    mock_app_state.settings.auth.require_local_auth = True
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        yield c


@pytest.fixture
def sync_client_remote(mock_app_state):
    """Variant : TestClient simulant une requête depuis une IP non-loopback."""
    app = create_app(app_state=mock_app_state)
    with TestClient(app, client=("192.168.1.50", 50000)) as c:
        yield c


# ---------------------------------------------------------------------------
# Sans auth requise : tout passe en local
# ---------------------------------------------------------------------------


class TestLocalNoAuth:
    def test_health_works(self, sync_client) -> None:
        r = sync_client.get("/health")
        assert r.status_code == 200

    def test_whoami_unauthenticated(self, sync_client) -> None:
        r = sync_client.get("/auth/whoami")
        assert r.status_code == 200
        data = r.json()
        assert data["authenticated"] is False
        assert data["context"] == "local"

    def test_invalid_token_rejected_even_in_local(self, sync_client) -> None:
        """Si on PRÉSENTE un token, il doit être valide. C'est une protection
        contre les fuites accidentelles (token périmé, etc.)."""
        r = sync_client.get(
            "/auth/whoami",
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert r.status_code == 401


# ---------------------------------------------------------------------------
# Auth requise (require_local_auth=True)
# ---------------------------------------------------------------------------


class TestLocalAuthRequired:
    def test_no_token_returns_401(self, sync_client_local_auth) -> None:
        r = sync_client_local_auth.get("/auth/whoami")
        assert r.status_code == 401
        assert "Bearer" in r.headers.get("WWW-Authenticate", "")

    def test_valid_token_works(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        issued = mock_app_state.token_store.create(label="test")
        r = sync_client_local_auth.get(
            "/auth/whoami",
            headers={"Authorization": f"Bearer {issued.secret}"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["authenticated"] is True
        assert data["token_id"] == issued.token_id

    def test_revoked_token_rejected(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        issued = mock_app_state.token_store.create()
        mock_app_state.token_store.revoke(issued.token_id)
        r = sync_client_local_auth.get(
            "/auth/whoami",
            headers={"Authorization": f"Bearer {issued.secret}"},
        )
        assert r.status_code == 401

    def test_health_still_exempt(self, sync_client_local_auth) -> None:
        """Healthcheck doit toujours répondre, même sans token."""
        r = sync_client_local_auth.get("/health")
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# Routes /auth/tokens (admin only)
# ---------------------------------------------------------------------------


class TestAdminRoutes:
    def test_create_token_requires_admin(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        # Token non-admin
        issued = mock_app_state.token_store.create(is_admin=False)
        r = sync_client_local_auth.post(
            "/auth/tokens",
            headers={"Authorization": f"Bearer {issued.secret}"},
            json={"label": "new"},
        )
        assert r.status_code == 403

    def test_admin_creates_token(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        admin = mock_app_state.token_store.create(is_admin=True)
        r = sync_client_local_auth.post(
            "/auth/tokens",
            headers={"Authorization": f"Bearer {admin.secret}"},
            json={"label": "delegated"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["secret"]  # secret retourné une fois
        assert data["label"] == "delegated"

    def test_list_tokens_admin_only(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        admin = mock_app_state.token_store.create(is_admin=True)
        mock_app_state.token_store.create(label="other")
        r = sync_client_local_auth.get(
            "/auth/tokens",
            headers={"Authorization": f"Bearer {admin.secret}"},
        )
        assert r.status_code == 200
        tokens = r.json()["tokens"]
        assert len(tokens) >= 2

    def test_revoke_other_token(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        admin = mock_app_state.token_store.create(is_admin=True)
        victim = mock_app_state.token_store.create()
        r = sync_client_local_auth.delete(
            f"/auth/tokens/{victim.token_id}",
            headers={"Authorization": f"Bearer {admin.secret}"},
        )
        assert r.status_code == 200

    def test_cannot_revoke_self(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        admin = mock_app_state.token_store.create(is_admin=True)
        r = sync_client_local_auth.delete(
            f"/auth/tokens/{admin.token_id}",
            headers={"Authorization": f"Bearer {admin.secret}"},
        )
        assert r.status_code == 400  # bad request : on bloque

    def test_revoke_unknown_token_404(
        self, sync_client_local_auth, mock_app_state
    ) -> None:
        admin = mock_app_state.token_store.create(is_admin=True)
        r = sync_client_local_auth.delete(
            "/auth/tokens/ghost",
            headers={"Authorization": f"Bearer {admin.secret}"},
        )
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# Contexte (local/remote) — TestClient → toujours local par défaut
# ---------------------------------------------------------------------------


class TestRequestContext:
    def test_local_context_in_whoami(self, sync_client) -> None:
        r = sync_client.get("/auth/whoami")
        assert r.json()["context"] == "local"

    def test_remote_context_requires_auth(self, sync_client_remote) -> None:
        """Même si require_local_auth=False, les requêtes REMOTE doivent
        obligatoirement présenter un token."""
        r = sync_client_remote.get("/auth/whoami")
        assert r.status_code == 401

    def test_remote_context_with_valid_token(
        self, sync_client_remote, mock_app_state
    ) -> None:
        issued = mock_app_state.token_store.create()
        r = sync_client_remote.get(
            "/auth/whoami",
            headers={"Authorization": f"Bearer {issued.secret}"},
        )
        assert r.status_code == 200
        assert r.json()["context"] == "remote"
        assert r.json()["authenticated"] is True

    def test_malformed_authorization_header_treated_as_no_token(
        self, sync_client
    ) -> None:
        """Un header malformé (pas Bearer) est ignoré silencieusement
        — c'est cohérent avec RFC 7235 et permet de cohabiter avec
        d'autres schemes côté reverse proxy."""
        r = sync_client.get(
            "/auth/whoami",
            headers={"Authorization": "Basic abc:def"},
        )
        # Pas de token Bearer extrait → considéré comme non authentifié
        # En local sans auth requise : 200
        assert r.status_code == 200
        assert r.json()["authenticated"] is False
