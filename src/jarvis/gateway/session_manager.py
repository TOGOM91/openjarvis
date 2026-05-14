"""Gestionnaire de sessions et de resume tokens.

Deux responsabilités :

1. **Sessions** : map session_id → ``Session`` de permissions. Au MVP,
   les sessions sont créées à la demande. Pas de persistance — au restart
   du serveur, les sessions sont perdues (on ré-crée avec rôle default).

2. **Resume tokens** : quand un cycle d'agent se termine avec
   ``confirmation_pending``, on stocke le state final sous un token, et
   on attend ``POST /chat/confirm`` pour le réinjecter dans le graphe.
   Les tokens expirent après un TTL (par défaut 30 min) — au-delà, le
   client doit relancer la demande.

Le manager est purement en mémoire — c'est intentionnel au MVP. Si on
veut survivre aux restarts, on persistera dans SQLite plus tard, mais ça
demande de sérialiser le AgentState complet (possible via Pydantic JSON).
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from jarvis.platform.errors import JarvisError
from jarvis.platform.permissions import (
    PermissionPolicy,
    Session,
    create_default_session,
)


class SessionNotFound(JarvisError):
    """Session inconnue."""


class ResumeTokenExpired(JarvisError):
    """Token de reprise expiré ou inconnu."""


@dataclass
class PendingResume:
    """Un cycle suspendu en attente de confirmation."""

    session_id: str
    state: dict[str, Any]  # AgentState sérialisé en dict
    created_at: float
    ttl_s: float = 1800.0  # 30 min par défaut

    def is_expired(self, now: float | None = None) -> bool:
        now = now if now is not None else time.time()
        return now > (self.created_at + self.ttl_s)


class SessionManager:
    """Gestion en mémoire des sessions et des resume tokens.

    Args:
        policy: PermissionPolicy pour créer les nouvelles sessions.
        resume_ttl_s: durée de vie des resume tokens (secondes).
    """

    def __init__(
        self,
        policy: PermissionPolicy,
        resume_ttl_s: float = 1800.0,
    ) -> None:
        self.policy = policy
        self.resume_ttl_s = resume_ttl_s
        self._sessions: dict[str, Session] = {}
        self._pending: dict[str, PendingResume] = {}

    # ---------------------- Sessions --------------------------------------
    def get_or_create(self, session_id: str | None = None) -> Session:
        """Récupère une session existante ou en crée une.

        Si ``session_id`` est None, on génère un nouvel id aléatoire.
        """
        if session_id is None:
            session_id = f"sess_{secrets.token_hex(8)}"
        if session_id not in self._sessions:
            self._sessions[session_id] = create_default_session(
                self.policy, session_id=session_id
            )
        return self._sessions[session_id]

    def get(self, session_id: str) -> Session:
        if session_id not in self._sessions:
            raise SessionNotFound(
                f"Session inconnue : {session_id}",
                context={"session_id": session_id},
            )
        return self._sessions[session_id]

    def list_sessions(self) -> list[Session]:
        return list(self._sessions.values())

    def has_pending_for(self, session_id: str) -> bool:
        return any(p.session_id == session_id for p in self._pending.values())

    # ---------------------- Resume tokens --------------------------------
    def store_pending(self, session_id: str, state: dict[str, Any]) -> str:
        """Stocke un state suspendu et retourne un resume token."""
        token = f"rt_{secrets.token_urlsafe(16)}"
        self._pending[token] = PendingResume(
            session_id=session_id,
            state=state,
            created_at=time.time(),
            ttl_s=self.resume_ttl_s,
        )
        return token

    def pop_pending(self, token: str) -> PendingResume:
        """Récupère et supprime un pending (un token ne sert qu'une fois).

        Raises:
            ResumeTokenExpired: token inconnu ou expiré.
        """
        self._cleanup_expired_locked()
        pending = self._pending.pop(token, None)
        if pending is None:
            raise ResumeTokenExpired(
                "Resume token inconnu ou expiré",
                context={"token_prefix": token[:8] if token else ""},
            )
        if pending.is_expired():
            raise ResumeTokenExpired(
                "Resume token expiré",
                context={"created_at": pending.created_at},
            )
        return pending

    def cleanup_expired(self) -> int:
        """Supprime tous les tokens expirés. Retourne le nombre supprimé."""
        return self._cleanup_expired_locked()

    def _cleanup_expired_locked(self) -> int:
        now = time.time()
        expired = [t for t, p in self._pending.items() if p.is_expired(now)]
        for t in expired:
            self._pending.pop(t, None)
        return len(expired)

    def pending_count(self) -> int:
        return len(self._pending)
