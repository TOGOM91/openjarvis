"""Hiérarchie d'exceptions de Jarvis.

Toutes les exceptions levées intentionnellement par le système héritent de
``JarvisError``. Cela permet à l'orchestrateur de distinguer les erreurs
attendues (qu'il sait gérer : replan, demande d'élévation, abandon propre)
des erreurs Python inattendues qui révèlent un bug.

Convention :
- Chaque exception porte un ``context: dict`` structuré, sérialisable JSON,
  exploitable par l'audit log et par le LLM critic en cas de replan.
- Le message est destiné aux humains. Le contexte est destiné aux machines.
- On ne lève jamais ``Exception`` brute dans le code métier.
"""

from __future__ import annotations

from typing import Any


class JarvisError(Exception):
    """Racine de toutes les exceptions intentionnelles du système.

    Args:
        message: message lisible par un humain.
        context: données structurées utiles au debug et à l'audit.
            Doit être JSON-sérialisable (str, int, float, bool, None,
            list, dict). Pas d'objets Python complexes.
    """

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context or {}

    def to_dict(self) -> dict[str, Any]:
        """Sérialisation utilisée par l'audit log."""
        return {
            "type": self.__class__.__name__,
            "message": self.message,
            "context": self.context,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmétique
        return f"{self.__class__.__name__}({self.message!r}, context={self.context!r})"


# ---------------------------------------------------------------------------
# Couche L1 — Platform
# ---------------------------------------------------------------------------


class PlatformError(JarvisError):
    """Erreurs liées à la plateforme : config, permissions, audit, sandbox."""


class ConfigError(PlatformError):
    """Configuration invalide, absente, ou non chargeable."""


class PermissionDenied(PlatformError):
    """Une action a été refusée par le système de permissions.

    L'orchestrateur peut catcher cette exception pour décider :
    - de demander une élévation temporaire à l'utilisateur,
    - ou d'abandonner proprement le plan.
    """


class AuditError(PlatformError):
    """Impossible d'écrire dans le journal d'audit. Bloquant par défaut :
    une action non auditée ne doit pas être exécutée silencieusement.
    """


class SandboxError(PlatformError):
    """Violation de sandbox : timeout, sortie de chroot, dépassement ressource."""


# ---------------------------------------------------------------------------
# Couches supérieures — placeholders, implémentation viendra avec les modules
# ---------------------------------------------------------------------------


class CapabilityError(JarvisError):
    """Erreurs dans la couche L3 (tools, memory, perception)."""


class ToolNotFound(CapabilityError):
    """Un tool référencé par le planner n'existe pas dans le registry."""


class ToolExecutionError(CapabilityError):
    """Un tool a échoué pendant son exécution. Replan possible."""


class MemoryError(CapabilityError):  # noqa: A001 - shadowing builtin volontaire
    """Erreur de lecture/écriture mémoire."""


class CognitionError(JarvisError):
    """Erreurs dans la couche L4 (router, planner, critic, LLM)."""


class LLMUnavailable(CognitionError):
    """Le modèle demandé n'est pas accessible (Ollama down, OOM, etc)."""


class LLMResponseError(CognitionError):
    """Le LLM a répondu, mais la réponse est invalide ou inexploitable."""


class PlanningError(CognitionError):
    """Le planner n'a pas pu produire un plan valide."""


class OrchestrationError(JarvisError):
    """Erreurs dans la couche L5 (graphe d'agent, état)."""


class MaxIterationsReached(OrchestrationError):
    """La boucle replan a atteint son maximum sans converger."""
