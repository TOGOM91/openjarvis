"""Interface stable du client LLM.

Ce module définit le **contrat** que toute implémentation de client LLM doit
respecter. C'est l'unique surface visible par les couches supérieures
(cognition, orchestrator) — elles ne connaissent jamais Ollama ou OpenAI
directement.

Le format des messages suit la convention OpenAI (``role`` + ``content`` +
optionnellement ``tool_calls`` / ``tool_call_id``) parce que c'est devenu le
standard de facto : Ollama, vLLM, llama.cpp server, OpenAI, Mistral, et
Anthropic acceptent tous une variante de cette forme. Ne pas inventer un
format propriétaire.

Convention : toutes les méthodes principales sont ``async``. Une implémentation
sync doit wrapper avec ``asyncio.run`` côté appelant.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Types de base
# ---------------------------------------------------------------------------


class Role(str, Enum):
    """Rôles des messages dans une conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(str, Enum):
    """Raison de fin de génération.

    Aligné sur les conventions OpenAI/Anthropic pour faciliter le mapping.
    """

    STOP = "stop"               # fin naturelle ou stop sequence atteinte
    LENGTH = "length"           # max_tokens atteint
    TOOL_CALLS = "tool_calls"   # le modèle veut appeler un tool
    ERROR = "error"             # erreur côté backend
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------


class ToolDefinition(BaseModel):
    """Définition d'un tool exposé au LLM.

    Format JSON Schema, compatible OpenAI function calling et Ollama.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolCall(BaseModel):
    """Un appel de tool émis par le LLM dans sa réponse."""

    model_config = ConfigDict(extra="forbid")

    id: str  # identifiant unique attribué par le backend (corrélation tool_result)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


class Message(BaseModel):
    """Un message dans une conversation.

    - ``content`` est requis pour les rôles user, system, tool.
    - Pour le rôle ``assistant``, ``content`` peut être vide si ``tool_calls``
      est non vide (le modèle a décidé d'appeler un tool plutôt que de répondre
      en texte).
    - ``tool_call_id`` est requis quand ``role == TOOL`` : il identifie l'appel
      auquel ce message est une réponse.
    - ``images`` : pour les modèles multimodaux (vision). Liste de PNG/JPEG
      encodés en base64 (sans préfixe data: URI — juste les bytes encodés).
      Les adapters convertissent au format attendu par leur backend.
    """

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # nom du tool, pour role=tool
    images: list[str] = Field(default_factory=list)  # base64 PNG/JPEG bytes

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str, images: list[str] | None = None) -> Message:
        return cls(role=Role.USER, content=content, images=images or [])

    @classmethod
    def assistant(
        cls, content: str = "", tool_calls: list[ToolCall] | None = None
    ) -> Message:
        return cls(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=tool_calls or [],
        )

    @classmethod
    def tool_result(
        cls, tool_call_id: str, content: str, name: str | None = None
    ) -> Message:
        return cls(
            role=Role.TOOL,
            content=content,
            tool_call_id=tool_call_id,
            name=name,
        )


# ---------------------------------------------------------------------------
# Réponses
# ---------------------------------------------------------------------------


class TokenUsage(BaseModel):
    """Comptage de tokens. Tous les backends ne le fournissent pas — 0 = inconnu."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMResponse(BaseModel):
    """Réponse complète d'une génération."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    finish_reason: FinishReason = FinishReason.UNKNOWN
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    # Latence end-to-end mesurée côté client
    latency_s: float = 0.0
    # Métadonnées libres du backend (utiles pour debug, jamais structurelles)
    raw_meta: dict[str, Any] = Field(default_factory=dict)


class StreamChunk(BaseModel):
    """Un fragment dans un flux de streaming."""

    model_config = ConfigDict(extra="forbid")

    delta: str = ""  # nouveau texte généré depuis le dernier chunk
    model: str
    finish_reason: FinishReason | None = None  # None tant que non terminé
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage | None = None  # généralement seulement sur le dernier chunk


class EmbeddingResponse(BaseModel):
    """Réponse d'un appel d'embedding."""

    model_config = ConfigDict(extra="forbid")

    vector: list[float]
    model: str
    dimensions: int
    latency_s: float = 0.0


# ---------------------------------------------------------------------------
# Options de génération
# ---------------------------------------------------------------------------


class GenerationOptions(BaseModel):
    """Paramètres de sampling et limites pour une génération.

    Tous les champs sont optionnels — chaque backend choisit ses propres
    défauts pour les champs non spécifiés. Le ``ModelRouter`` enrichira ces
    options selon le ``TaskType``.
    """

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: list[str] = Field(default_factory=list)
    seed: int | None = None
    # Format de sortie forcé : "json" pour JSON-mode, None pour libre
    response_format: str | None = None
    # Tools disponibles pour cet appel
    tools: list[ToolDefinition] = Field(default_factory=list)
    # Force l'utilisation de tools (auto / none / required / specific)
    tool_choice: str | None = None


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


class LLMClient(ABC):
    """Contrat stable pour tout client LLM.

    Implémentations connues :
    - ``OllamaClient`` (adapters/llm/ollama_client.py)
    - À venir : vLLMClient, OpenAIClient, AnthropicClient…
    """

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Nom du modèle utilisé si ``model`` n'est pas spécifié dans l'appel."""

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> LLMResponse:
        """Génère une réponse complète (non streamée).

        Raises:
            LLMUnavailable: backend injoignable, modèle non chargé, OOM.
            LLMResponseError: réponse reçue mais malformée ou inexploitable.
        """

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Génère une réponse en streaming.

        Note: méthode normale (non ``async``) retournant un ``AsyncIterator``
        pour qu'on puisse écrire ``async for chunk in client.stream(...)``
        directement.
        """

    @abstractmethod
    async def embed(
        self, text: str, model: str | None = None
    ) -> EmbeddingResponse:
        """Calcule l'embedding d'un texte."""

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Liste les modèles disponibles sur le backend."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Vérifie si le backend est joignable. Ne lève pas — retourne bool."""

    async def aclose(self) -> None:
        """Ferme les ressources (connexions HTTP). Override si nécessaire."""
        return None
