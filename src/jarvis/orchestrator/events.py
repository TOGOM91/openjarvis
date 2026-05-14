"""Événements émis par le graphe d'orchestration pendant l'exécution.

Chaque type d'événement est un Pydantic model sérialisable en JSON. Le
champ ``type`` identifie l'événement — c'est une discriminated union au
sens "consommateur regarde type et dispatch", pas au sens Pydantic strict
(on garde des modèles séparés plutôt que des Unions tagged, plus simple).

Convention :
- Tous les events portent ``timestamp`` (epoch seconds) et ``session_id``.
- Le payload est minimal mais auto-suffisant — un client qui reçoit un
  ``step_completed`` n'a pas besoin de l'event ``step_started`` pour
  l'afficher (idempotence en cas de reconnect).

Ces events sont émis par les nœuds quand ils ont quelque chose à dire.
Le système est *opt-in* via ``Deps.event_bus`` : si None, aucun event
n'est émis et l'orchestrateur fonctionne comme avant.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _BaseEvent(BaseModel):
    """Champs communs à tous les events."""

    model_config = ConfigDict(extra="forbid")

    type: str
    session_id: str
    timestamp: float = Field(default_factory=time.time)


class CycleStartedEvent(_BaseEvent):
    type: Literal["cycle_started"] = "cycle_started"
    intent: str
    iteration: int


class PlanProducedEvent(_BaseEvent):
    """Le planner a produit (ou re-produit) un plan."""

    type: Literal["plan_produced"] = "plan_produced"
    iteration: int
    # Résumé léger des étapes — pas les arguments complets pour éviter le bloat
    steps: list[dict[str, Any]] = Field(default_factory=list)


class StepStartedEvent(_BaseEvent):
    type: Literal["step_started"] = "step_started"
    step_id: str
    tool: str
    index: int  # position dans le plan (0-indexed)


class StepCompletedEvent(_BaseEvent):
    type: Literal["step_completed"] = "step_completed"
    step_id: str
    tool: str
    success: bool
    summary: str = ""
    error: str = ""
    duration_s: float = 0.0


class VerificationEvent(_BaseEvent):
    type: Literal["verification"] = "verification"
    is_satisfactory: bool
    score: float
    rationale: str = ""
    suggested_next: str | None = None


class ConfirmationRequiredEvent(_BaseEvent):
    """L'agent attend une confirmation utilisateur. Le client doit appeler
    HTTP /chat/confirm avec ``resume_token`` (qui sera fourni dans
    l'event ``done`` ou via une route séparée — ici, on signale juste)."""

    type: Literal["confirmation_required"] = "confirmation_required"
    tool: str
    arguments: dict[str, Any]
    reason: str
    required_scopes: list[str]


class ErrorEvent(_BaseEvent):
    type: Literal["error"] = "error"
    node: str
    error_type: str
    message: str


class DoneEvent(_BaseEvent):
    """Cycle terminé. Le client peut fermer le WS après réception."""

    type: Literal["done"] = "done"
    status: Literal["completed", "failed", "confirmation_required"]
    final_answer: str | None = None
    iterations: int = 0
    resume_token: str | None = None


# Pour le sérialiseur du bus : permet model_dump() polymorphe
AnyEvent = (
    CycleStartedEvent
    | PlanProducedEvent
    | StepStartedEvent
    | StepCompletedEvent
    | VerificationEvent
    | ConfirmationRequiredEvent
    | ErrorEvent
    | DoneEvent
)
