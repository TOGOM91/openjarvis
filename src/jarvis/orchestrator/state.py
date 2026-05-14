"""État de l'agent — circule entre les nœuds du graphe LangGraph.

Convention LangGraph :
- L'``AgentState`` est une ``TypedDict``-like (ici un BaseModel Pydantic).
- Les nœuds retournent un *patch* (dict partiel) ; LangGraph fusionne.
- Pour les champs liste qu'on veut **append** entre nœuds plutôt que
  remplacer, on utilise ``Annotated[list[X], operator.add]``. C'est crucial
  pour observations, action_results, errors — sinon chaque nœud écrase
  les contributions des précédents.

Le state est conçu pour être :
- **Sérialisable JSON** (pour les checkpoints LangGraph) — d'où Pydantic.
- **Immuable conceptuellement** — on ne mute pas, on crée des patches.
- **Inspectable** — chaque champ a une sémantique précise pour le debug.
"""

from __future__ import annotations

import operator
import time
import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


class PlanStep(BaseModel):
    """Une étape atomique du plan produit par le planner."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: f"step_{uuid.uuid4().hex[:8]}")
    tool: str  # nom du tool dans le registry
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Le LLM explique pourquoi cette étape — précieux pour le critic et l'audit
    rationale: str = ""


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------


class Observation(BaseModel):
    """Une perception/lecture du monde réalisée pendant le cycle."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["memory", "fs", "screen", "shell", "system"]
    content: str
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


class ActionRecord(BaseModel):
    """Trace d'une action exécutée pendant le cycle."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    # On ne stocke pas le ToolResult brut (potentiellement énorme) — un
    # résumé exploitable par le critic et l'audit. Le payload complet vit
    # dans l'audit log JSONL si on a besoin de l'historique exact.
    summary: str = ""
    error: str = ""
    error_type: str = ""
    duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


class Verification(BaseModel):
    """Jugement du critic sur l'exécution du plan."""

    model_config = ConfigDict(extra="forbid")

    is_satisfactory: bool
    score: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    # Si non satisfaisant : indication pour le replan ("réessaye étape 2
    # avec un autre chemin", "demande à l'utilisateur de préciser X").
    suggested_next: str | None = None


# ---------------------------------------------------------------------------
# Erreur
# ---------------------------------------------------------------------------


class ErrorRecord(BaseModel):
    """Trace d'une erreur rencontrée pendant un nœud."""

    model_config = ConfigDict(extra="forbid")

    node: str  # nom du nœud où l'erreur s'est produite
    type: str  # classe d'exception
    message: str
    context: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Confirmation pending
# ---------------------------------------------------------------------------


class ConfirmationRequest(BaseModel):
    """Détail d'une confirmation demandée à l'utilisateur.

    Quand un nœud `validate` rencontre une action qui requiert confirmation,
    il pose ce champ dans le state, ce qui déclenche un ``interrupt``
    LangGraph. L'orchestrateur expose cet objet à la GUI/CLI, attend la
    réponse user, puis reprend le graphe.
    """

    model_config = ConfigDict(extra="forbid")

    step_id: str
    tool: str
    arguments: dict[str, Any]
    reason: str  # raison lisible : "scope dangereux fs.write"
    required_scopes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# AgentState
# ---------------------------------------------------------------------------


class AgentState(BaseModel):
    """L'état complet d'une exécution d'agent.

    Convention LangGraph : on utilise ``Annotated[..., operator.add]`` pour
    les listes qu'on accumule entre nœuds. Pour les autres champs, le
    dernier write l'emporte.
    """

    model_config = ConfigDict(extra="forbid")

    # === Inputs (immutables après bootstrap) ===
    intent: str
    session_id: str

    # === Perception ===
    memory_context: list[dict[str, Any]] = Field(default_factory=list)
    observations: Annotated[list[Observation], operator.add] = Field(
        default_factory=list
    )

    # === Planning ===
    plan: list[PlanStep] | None = None
    current_step: int = 0

    # === Execution ===
    action_results: Annotated[list[ActionRecord], operator.add] = Field(
        default_factory=list
    )

    # === Verification ===
    verification: Verification | None = None

    # === Confirmation (interrupt) ===
    confirmation_pending: ConfirmationRequest | None = None
    confirmation_decision: Literal["pending", "accepted", "rejected"] | None = None

    # === Meta ===
    iteration: int = 0
    max_iterations: int = 5
    errors: Annotated[list[ErrorRecord], operator.add] = Field(default_factory=list)
    final_answer: str | None = None
    # Flag de terminaison logique (utilisé par les edges conditionnels)
    done: bool = False
    # Tracé du sub-agent choisi par le dispatcher (rempli par MetaGraph).
    # Optionnel — None quand on invoque le graphe directement sans dispatcher.
    dispatcher_meta: dict[str, Any] | None = None
