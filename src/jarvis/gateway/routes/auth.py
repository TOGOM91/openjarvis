"""Routes /auth — gestion des tokens API.

Endpoints :
- POST /auth/tokens         crée un nouveau token (admin only)
- GET  /auth/tokens         liste les tokens (admin only)
- DELETE /auth/tokens/{id}  révoque un token (admin only)
- GET  /auth/whoami         info du token courant (any)

Le secret n'est exposé QU'UNE FOIS à la création — ensuite on ne peut
plus le retrouver.

"Admin only" = le token courant a ``is_admin=True``.
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from jarvis.platform.auth import TokenNotFound

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# Schémas
# ---------------------------------------------------------------------------


class CreateTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(default="", max_length=120)
    scopes: list[str] = Field(default_factory=list)
    ttl_s: float | None = Field(default=None, ge=1)
    is_admin: bool = False


class CreateTokenResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token_id: str
    secret: str  # ne sera jamais re-révélé
    label: str
    scopes: list[str]
    is_admin: bool
    expires_at: float | None


class TokenInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token_id: str
    label: str
    scopes: list[str]
    is_admin: bool
    created_at: float
    expires_at: float | None


class TokensListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tokens: list[TokenInfo]


class WhoAmIResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authenticated: bool
    token_id: str | None = None
    label: str | None = None
    is_admin: bool = False
    context: Literal["local", "remote"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_admin(request: Request) -> None:
    """Lève 403 si le token courant n'est pas admin."""
    record = getattr(request.state, "token_record", None)
    if record is None or not record.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Accès admin requis.",
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/tokens", response_model=CreateTokenResponse)
async def create_token(
    payload: CreateTokenRequest, request: Request
) -> CreateTokenResponse:
    """Crée un nouveau token. Admin only.

    **Le secret retourné ne pourra plus être récupéré ensuite.** Copier
    immédiatement.
    """
    _require_admin(request)
    app_state = request.app.state.app_state
    issued = app_state.token_store.create(
        label=payload.label,
        scopes=payload.scopes,
        ttl_s=payload.ttl_s,
        is_admin=payload.is_admin,
    )
    logger.info(
        "Token créé : id=%s label=%s admin=%s by=%s",
        issued.token_id, payload.label, payload.is_admin,
        getattr(request.state, "token_id", None),
    )
    return CreateTokenResponse(
        token_id=issued.token_id,
        secret=issued.secret,
        label=issued.record.label,
        scopes=issued.record.scopes,
        is_admin=issued.record.is_admin,
        expires_at=issued.record.expires_at,
    )


@router.get("/tokens", response_model=TokensListResponse)
async def list_tokens(request: Request) -> TokensListResponse:
    """Liste tous les tokens (sans secrets). Admin only."""
    _require_admin(request)
    app_state = request.app.state.app_state
    records = app_state.token_store.list_tokens()
    return TokensListResponse(
        tokens=[
            TokenInfo(
                token_id=r.token_id,
                label=r.label,
                scopes=r.scopes,
                is_admin=r.is_admin,
                created_at=r.created_at,
                expires_at=r.expires_at,
            )
            for r in records
        ]
    )


@router.delete("/tokens/{token_id}")
async def revoke_token(token_id: str, request: Request) -> dict:
    """Révoque un token. Admin only.

    Un admin ne peut PAS révoquer son propre token (sécurité : éviter de
    se locker out sans le savoir)."""
    _require_admin(request)
    current = getattr(request.state, "token_id", None)
    if current == token_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Impossible de révoquer son propre token.",
        )
    app_state = request.app.state.app_state
    deleted = app_state.token_store.revoke(token_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Token inconnu : {token_id}",
        )
    logger.info("Token révoqué : id=%s by=%s", token_id, current)
    return {"revoked": True}


@router.get("/whoami", response_model=WhoAmIResponse)
async def whoami(request: Request) -> WhoAmIResponse:
    """Info sur le token courant. Accessible à tout requesteur authentifié
    (ou non, en local sans auth)."""
    record = getattr(request.state, "token_record", None)
    context = getattr(request.state, "context", None)
    context_value = context.value if context else "local"
    if record is None:
        return WhoAmIResponse(authenticated=False, context=context_value)
    return WhoAmIResponse(
        authenticated=True,
        token_id=record.token_id,
        label=record.label,
        is_admin=record.is_admin,
        context=context_value,
    )
