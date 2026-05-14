"""Routeur multi-modèle.

Le ``ModelRouter`` est l'unique entrée par laquelle tout le code de cognition
appelle un LLM. Il :

1. Choisit le modèle approprié selon le ``TaskType`` (depuis ``RoutingPolicy``).
2. Applique les options de génération par défaut associées à la tâche.
3. Fait du fallback en cascade : si le modèle préféré est ``LLMUnavailable``,
   essaie les fallbacks dans l'ordre. Un flag ``degraded`` signale qu'on
   n'a pas pu utiliser le modèle préféré.
4. Logue chaque tentative pour debug (sans bruit en cas de succès au premier
   essai).

Le routeur ne fait *pas* de health-check préventif : on tente d'abord, on
fallback ensuite. Un health-check ferait perdre du temps quand tout va bien.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from jarvis.adapters.llm.base import (
    EmbeddingResponse,
    GenerationOptions,
    LLMClient,
    LLMResponse,
    Message,
    StreamChunk,
)
from jarvis.cognition.router.policies import RoutingPolicy, TaskType
from jarvis.platform.errors import LLMUnavailable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Résultat enrichi
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutedResponse:
    """Réponse + métadonnées de routage.

    Wrapper autour de ``LLMResponse`` qui ajoute la traçabilité du routage :
    quel modèle a finalement servi, lequel était préféré, et si on a dû
    fallback (mode dégradé).
    """

    response: LLMResponse
    task_type: TaskType
    preferred_model: str
    used_model: str
    attempts: tuple[str, ...]
    degraded: bool = False  # True si used_model != preferred_model
    errors: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Routeur
# ---------------------------------------------------------------------------


class ModelRouter:
    """Routeur multi-modèle.

    Args:
        client: client LLM sous-jacent. Au MVP, un seul client suffit (Ollama).
            À terme, on pourra wrapper plusieurs clients (local + cloud)
            derrière le router.
        policy: politique de routage chargée depuis ``models.yaml``.
    """

    def __init__(self, client: LLMClient, policy: RoutingPolicy) -> None:
        self.client = client
        self.policy = policy

    # ---------------------- API publique ----------------------------------
    async def invoke(
        self,
        task_type: TaskType,
        messages: list[Message],
        options: GenerationOptions | None = None,
    ) -> RoutedResponse:
        """Exécute une génération pour un type de tâche.

        Applique les options de la policy, surchargées par ``options`` si
        fourni. Fait du fallback en cascade sur les modèles candidats.

        Raises:
            LLMUnavailable: tous les candidats ont échoué.
        """
        task_policy = self.policy.policy_for(task_type)
        candidates = task_policy.candidates
        if not candidates:
            raise LLMUnavailable(
                f"Aucun modèle candidat pour {task_type.value}",
                context={"task_type": task_type.value},
            )
        merged_opts = task_policy.to_generation_options(options)

        attempts: list[str] = []
        errors: list[str] = []
        for model in candidates:
            attempts.append(model)
            try:
                response = await self.client.generate(
                    messages, model=model, options=merged_opts
                )
                degraded = model != task_policy.preferred
                if degraded:
                    logger.warning(
                        "ModelRouter dégradé : %s indispo, fallback vers %s pour %s",
                        task_policy.preferred,
                        model,
                        task_type.value,
                    )
                return RoutedResponse(
                    response=response,
                    task_type=task_type,
                    preferred_model=task_policy.preferred,
                    used_model=model,
                    attempts=tuple(attempts),
                    degraded=degraded,
                    errors=tuple(errors),
                )
            except LLMUnavailable as e:
                errors.append(f"{model}: {e.message}")
                logger.info(
                    "ModelRouter fallback : %s indisponible pour %s (%s)",
                    model,
                    task_type.value,
                    e.message,
                )
                continue

        raise LLMUnavailable(
            f"Tous les modèles ont échoué pour {task_type.value}",
            context={
                "task_type": task_type.value,
                "attempts": attempts,
                "errors": errors,
            },
        )

    async def stream(
        self,
        task_type: TaskType,
        messages: list[Message],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Streame une réponse.

        Note importante : le fallback n'est *pas* applicable en streaming une
        fois qu'un chunk a déjà été émis (l'appelant les a déjà consommés).
        On fallback uniquement si le premier appel échoue avant tout chunk.
        """
        task_policy = self.policy.policy_for(task_type)
        candidates = task_policy.candidates
        if not candidates:
            raise LLMUnavailable(
                f"Aucun modèle candidat pour {task_type.value}",
                context={"task_type": task_type.value},
            )
        merged_opts = task_policy.to_generation_options(options)

        errors: list[str] = []
        for model in candidates:
            try:
                stream = self.client.stream(messages, model=model, options=merged_opts)
                first_chunk = await stream.__anext__()
                yield first_chunk
                # Une fois le premier chunk passé, on est engagé : pas de retry.
                async for chunk in stream:
                    yield chunk
                return
            except StopAsyncIteration:
                # Stream vide — considérer comme un succès silencieux
                return
            except LLMUnavailable as e:
                errors.append(f"{model}: {e.message}")
                logger.info(
                    "ModelRouter stream fallback : %s indisponible pour %s",
                    model,
                    task_type.value,
                )
                continue

        raise LLMUnavailable(
            f"Tous les modèles ont échoué pour stream {task_type.value}",
            context={"task_type": task_type.value, "errors": errors},
        )

    async def embed(self, text: str) -> EmbeddingResponse:
        """Calcule l'embedding d'un texte via le modèle d'embedding routé."""
        task_policy = self.policy.policy_for(TaskType.EMBEDDING)
        candidates = task_policy.candidates
        if not candidates:
            raise LLMUnavailable(
                "Aucun modèle d'embedding configuré",
                context={"task_type": TaskType.EMBEDDING.value},
            )
        errors: list[str] = []
        for model in candidates:
            try:
                return await self.client.embed(text, model=model)
            except LLMUnavailable as e:
                errors.append(f"{model}: {e.message}")
                continue
        raise LLMUnavailable(
            "Tous les modèles d'embedding ont échoué",
            context={"errors": errors},
        )
