"""Schémas Pydantic de l'API HTTP.

Convention :
- Tous les schémas sont des Pydantic BaseModel avec `extra="forbid"` pour
  rejeter les payloads inattendus.
- Les schémas sont stables (versionnés via ADR avant de changer).
- Pas de leak du AgentState complet : on expose un sous-ensemble propre.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """POST /chat — invocation initiale."""

    model_config = ConfigDict(extra="forbid")

    intent: str = Field(min_length=1, max_length=10_000)
    session_id: str | None = None  # None → on en crée un
    max_iterations: int = Field(default=5, ge=1, le=20)
    # Étape 12 : si True, on passe par le MetaGraph qui détecte le domaine
    # et délègue à un sub-agent spécialisé. Si False (défaut), comportement
    # historique : on utilise le graphe complet directement.
    use_dispatcher: bool = False


class ActionSummary(BaseModel):
    """Résumé d'une action exécutée — exposé au client."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    success: bool
    summary: str = ""
    error: str = ""
    duration_s: float = 0.0


class ConfirmationPayload(BaseModel):
    """Détail d'une confirmation requise."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, Any]
    reason: str
    required_scopes: list[str]


class ChatResponse(BaseModel):
    """Réponse de /chat.

    Trois états possibles :
    - ``status=completed`` : le cycle est terminé, ``final_answer`` rempli.
    - ``status=confirmation_required`` : un tool dangereux requiert une
      confirmation utilisateur. Le client doit appeler /chat/confirm avec
      ``resume_token`` pour reprendre.
    - ``status=failed`` : le cycle s'est terminé sans réponse satisfaisante
      (max iterations atteint, erreur, etc.). ``errors`` contient le détail.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "confirmation_required", "failed"]
    session_id: str
    final_answer: str | None = None
    actions: list[ActionSummary] = Field(default_factory=list)
    iterations: int = 0
    # Si status == confirmation_required
    resume_token: str | None = None
    confirmation: ConfirmationPayload | None = None
    # Erreurs éventuelles (debug, lisible)
    errors: list[str] = Field(default_factory=list)


class ConfirmRequest(BaseModel):
    """POST /chat/confirm — reprise après confirmation."""

    model_config = ConfigDict(extra="forbid")

    resume_token: str
    decision: Literal["accepted", "rejected"]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class ToolInfo(BaseModel):
    """Représentation d'un tool exposée par GET /tools."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    scopes: list[str]
    requires_confirmation: bool
    parameters_schema: dict[str, Any]


class ToolsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: list[ToolInfo]
    session_id: str | None = None


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


class MemorySearchRequest(BaseModel):
    """GET /memory/search params (via query string ou body)."""

    model_config = ConfigDict(extra="forbid")

    query: str = ""
    tags: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=1, le=100)


class MemoryHitInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    content: str
    score: float
    tags: list[str]
    importance: float
    created_at: float


class MemorySearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hits: list[MemoryHitInfo]
    count: int


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    llm_available: bool
    tools_count: int
    memory_count: int


class SessionInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    role: str
    has_pending_resume: bool
    active_scopes: list[str]


class SessionsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionInfo]
