"""Middleware d'authentification de la gateway.

Logique :

1. Détecte le contexte de la requête (local vs remote) selon l'IP source.
2. Valide le token Bearer dans le header ``Authorization`` si :
   - l'auth est activée (``app.state.auth_required is True``)
   - OU le contexte est ``REMOTE`` (toujours obligatoire en remote)
3. Attache à ``request.state`` :
   - ``token_record`` : le ``TokenRecord`` validé (ou None en local sans auth)
   - ``context`` : ``RequestContext.LOCAL`` ou ``REMOTE``
   - ``token_id`` : l'id court du token (pour les logs/audit)

Routes système exemptées : ``/health``, ``/docs``, ``/openapi.json``,
``/redoc`` — accessibles sans token pour permettre monitoring et
discovery.

Convention :
- 401 si auth requise mais token manquant.
- 403 si token valide mais scopes insuffisants (géré côté tools via
  PermissionChecker, pas ici).
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any

from fastapi import HTTPException, Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from jarvis.platform.auth import AuthError, TokenStore
from jarvis.platform.permissions import RequestContext

logger = logging.getLogger(__name__)


# Routes accessibles sans authentification.
EXEMPT_PATHS: frozenset[str] = frozenset({
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/docs/oauth2-redirect",
})


def is_local_address(host: str | None) -> bool:
    """Vrai si l'IP est locale (127.0.0.1, ::1, ou socket Unix)."""
    if not host:
        # ASGI peut ne pas fournir d'host pour les sockets Unix
        return True
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback
    except ValueError:
        # Hostname non résolu → considérer remote par prudence
        return False


def _detect_context(request: Request) -> RequestContext:
    """Détermine le contexte (local/remote) selon l'IP source."""
    client = request.client
    host = client.host if client else None
    return RequestContext.LOCAL if is_local_address(host) else RequestContext.REMOTE


def _extract_bearer(request: Request) -> str | None:
    """Extrait le secret Bearer du header Authorization, ou None."""
    auth = request.headers.get("authorization")
    if not auth:
        return None
    parts = auth.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


class AuthMiddleware(BaseHTTPMiddleware):
    """Middleware FastAPI qui injecte ``token_record`` et ``context``
    dans ``request.state``.

    Args:
        token_store: TokenStore qui valide les tokens.
        auth_required: si False, les requêtes LOCAL sans token sont
            autorisées. Les requêtes REMOTE restent toujours soumises
            à auth quel que soit ce flag (sécurité par défaut).
    """

    def __init__(
        self,
        app,
        token_store: TokenStore,
        auth_required: bool = False,
    ) -> None:
        super().__init__(app)
        self.token_store = token_store
        self.auth_required = auth_required

    async def dispatch(self, request: Request, call_next) -> Response:
        context = _detect_context(request)
        request.state.context = context
        request.state.token_record = None
        request.state.token_id = None

        # Routes exemptes (health, docs)
        if request.url.path in EXEMPT_PATHS:
            return await call_next(request)

        # WebSocket : on traite l'auth via query param ?token=... ou header
        # — le middleware HTTP ne capture pas les WS, donc c'est géré côté
        # route. On laisse passer ici.
        if request.scope.get("type") == "websocket":
            return await call_next(request)

        token_secret = _extract_bearer(request)
        must_auth = self.auth_required or context is RequestContext.REMOTE

        if token_secret is None:
            if must_auth:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={
                        "detail": "Authentification requise (header Authorization: Bearer <token>)",
                        "context": context.value,
                    },
                    headers={"WWW-Authenticate": "Bearer"},
                )
            # Mode local sans auth : on laisse passer
            return await call_next(request)

        # On a un token : on doit le valider, même en local
        try:
            record = self.token_store.authenticate(token_secret)
        except AuthError as e:
            logger.warning(
                "Auth refused (context=%s) : %s", context.value, e.message
            )
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": e.message},
                headers={"WWW-Authenticate": "Bearer"},
            )

        request.state.token_record = record
        request.state.token_id = record.token_id
        logger.debug(
            "Auth OK token_id=%s context=%s path=%s",
            record.token_id, context.value, request.url.path,
        )
        return await call_next(request)
